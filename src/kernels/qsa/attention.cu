// QSA sparse attention over the paged KV cache: selected 4-token blocks plus the tail (or the
// whole causal prefix when the indexer is dense), FP32 online softmax, gated BF16 output.
#include "kernels/qsa/qsa.h"

#include "core/device.h"
#include "kernels/common/math.cuh"
#include "kernels/common/memory.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/hadamard_d256.cuh"
#include "kernels/qsa/nvfp4_group16_codec.cuh"
#include "kernels/qsa/paged_kv_address.cuh"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

constexpr int kWarps        = 4;
constexpr int kThreads      = kWarps * 32;
constexpr bool kHalfGroup   = qsa::kGroup <= 8;  // 8 query heads/KV head -> only upper 8 MMA rows exist
constexpr int kRows         = kHalfGroup ? 8 : 16;  // stored smem rows for Q, S, P
// 32-key chunks keep the CTA well within 2 CTAs/SM on sm_120's 100 KB smem.
constexpr int kChunkKeys    = 32;
constexpr int kD            = qsa::kHeadDim;
constexpr int kStride       = kD + 8;           // halves per smem row (528 B: conflict-free ldmatrix)
constexpr int kSStride      = kChunkKeys + 4;   // floats per score row
constexpr int kPStride      = kChunkKeys + 8;   // halves per P row
constexpr int kOStride      = kD + 4;           // floats per output row (finalization)
constexpr int kSplitTokenLimit = 16;  // decode/verify widths use split-K + merge
// At most 33 splits: every split of a full 2051-key list gets >= 2 chunks, which measured as fast
// as 1-chunk splits while halving the merge traffic.
constexpr int kMaxSplits    = 33;
constexpr float kScaleLog2  = 0.0625f * 1.4426950408889634f;  // 1/16 * log2(e)

struct SharedLayout {
    static constexpr int q     = 0;
    static constexpr int k     = q + kRows * kStride * 2;
    static constexpr int v     = k + kChunkKeys * kStride * 2;
    static constexpr int s     = v + kChunkKeys * kStride * 2;
    static constexpr int p     = s + kRows * kSStride * 4;
    static constexpr int p_lo  = p + kRows * kPStride * 2;
    static constexpr int pos   = p_lo + kRows * kPStride * 2;
    static constexpr int alpha = pos + kChunkKeys * 4;
    static constexpr int l      = alpha + kRows * 4;
    static constexpr int kscale = l + kRows * 4;
    static constexpr int vscale = kscale + kChunkKeys * 4;
    static constexpr int u_cur  = vscale + kChunkKeys * 4;
    static constexpr int bytes  = u_cur + 4;
};
static_assert(kRows * kOStride * 4 <= kChunkKeys * kStride * 2, "output staging reuses sK");

// K8V4 and K8V8 store Hadamard-rotated K/V and multiply in FP16; BF16 stores K/V as is.
template <QsaKvFormat Format>
inline constexpr bool kRotated   = Format != QsaKvFormat::BF16;
template <QsaKvFormat Format>
inline constexpr bool kSplitHiLo = Format == QsaKvFormat::BF16;

template <QsaKvFormat Format>
struct Elem;
template <>
struct Elem<QsaKvFormat::BF16> {
    using type = __nv_bfloat16;
    __device__ static unsigned pack(float lo, float hi) { return pack_bf16x2(lo, hi); }
    __device__ static type from_float(float x) { return __float2bfloat16_rn(x); }
    __device__ static float to_float(type x) { return __bfloat162float(x); }
    __device__ static float2 unpack(unsigned bits) { return bf16x2_bits_to_float2(bits); }
    __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
        mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
    __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
        float z2 = 0.0f, z3 = 0.0f;
        mma_bf16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
    }
};
template <>
struct Elem<QsaKvFormat::K8V4> {
    using type = __half;
    __device__ static unsigned pack(float lo, float hi) { return pack_f16x2(lo, hi); }
    __device__ static type from_float(float x) { return __float2half_rn(x); }
    __device__ static float to_float(type x) { return __half2float(x); }
    __device__ static float2 unpack(unsigned bits) { return __half22float2(half2_from_bits(bits)); }
    __device__ static void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
        mma_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
    __device__ static void mma_half(float (&c)[2], const unsigned (&a)[2], unsigned b0, unsigned b1) {
        float z2 = 0.0f, z3 = 0.0f;
        mma_f16(c[0], c[1], z2, z3, a[0], 0u, a[1], 0u, b0, b1);
    }
};
template <>
struct Elem<QsaKvFormat::K8V8> : Elem<QsaKvFormat::K8V4> {};

struct KvPlanes {
    const void* k;
    const void* v;
    const void* k_scale;
    const void* v_scale;
};

// Attended key list of one query: dense (all of 0..p) or the selected blocks then the tail.
struct KeyList {
    int keys;
    int selected_keys;  // 4 * selected blocks (0 when dense)
    int tail_start;
    bool dense;
    __device__ int position(const std::int32_t* __restrict__ sel, int i) const {
        if (dense) return i;
        if (i < selected_keys) return sel[i >> 2] * qsa::kBlock + (i & 3);
        return tail_start + (i - selected_keys);
    }
};

__device__ __forceinline__ KeyList make_key_list(std::int32_t p, std::int32_t count) {
    const int nb = (p + 1) / qsa::kBlock;
    KeyList list;
    list.dense = nb <= qsa::kTopBlocks;
    if (list.dense) {
        list.keys = p + 1;
        list.selected_keys = 0;
        list.tail_start = 0;
    } else {
        list.selected_keys = count * qsa::kBlock;
        list.tail_start    = nb * qsa::kBlock;
        list.keys          = list.selected_keys + (p + 1 - list.tail_start);
    }
    return list;
}

__device__ __forceinline__ int resolve_kv_phys_pos(int p,
                                                   const std::int32_t* __restrict__ block_table) {
    const int page = (block_table != nullptr) ? __ldg(&block_table[p >> kPagedKVPageShift])
                                              : (p >> kPagedKVPageShift);
    return (page << kPagedKVPageShift) | (p & kPagedKVPageMask);
}

template <int KvHeads>
__device__ __forceinline__ std::int64_t phys_pos_fp8_code_off(int phys_pos, int kv_head, int d) {
    if constexpr (KvHeads == 1) {
        return (static_cast<std::int64_t>(phys_pos) << 8) + d;
    } else {
        const int page = phys_pos >> kPagedKVPageShift;
        const int off  = phys_pos & kPagedKVPageMask;
        return kv_cache_fp8_code_index<qsa::TpGeometry<KvHeads>>(page, kv_head, d, off);
    }
}

template <int KvHeads>
__device__ __forceinline__ std::int64_t phys_pos_fp8_scale_off(int phys_pos, int kv_head) {
    if constexpr (KvHeads == 1) {
        return static_cast<std::int64_t>(phys_pos);
    } else {
        const int page = phys_pos >> kPagedKVPageShift;
        const int off  = phys_pos & kPagedKVPageMask;
        return kv_cache_fp8_scale_index<qsa::TpGeometry<KvHeads>>(page, kv_head, off);
    }
}

// Gathers one chunk of K and V (kChunkKeys keys, positions in pos[], -1 = padding) into shared
// memory. BF16: copied. K8V4/K8V8: K as its E4M3 codes in FP16 (exact) with the per-key FP16 row
// scale in kscale[] (applied to the FP32 scores). K8V4 V: E2M1 code * E4M3 group scale in FP16
// (exact). K8V8 V: E4M3 codes in FP16 (exact) with the per-key scale in vscale[] (folded into
// the probabilities). Ends with the data visible to the CTA.
template <QsaKvFormat Format, int KvHeads>
__device__ __forceinline__ void load_chunk(const KvPlanes& cache, int kv_head, const int* pos,
                                           const std::int32_t* __restrict__ block_table,
                                           typename Elem<Format>::type* sk,
                                           typename Elem<Format>::type* sv, float* kscale,
                                           float* vscale, int thread) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    if constexpr (Format == QsaKvFormat::BF16) {
        const auto* k = static_cast<const __nv_bfloat16*>(cache.k);
        const auto* v = static_cast<const __nv_bfloat16*>(cache.v);
        constexpr int kParts = kD / 8;  // 16-byte parts per row
#pragma unroll
        for (int j = 0; j < kChunkKeys * kParts / kThreads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kParts;
            const int part = idx % kParts;
            const int p    = pos[key];
            const std::int64_t off =
                p >= 0 ? paged_kv_position_offset<kD, Geometry::kKvHeads>(kv_head, p, part * 8,
                                                                          block_table)
                       : 0;
            cp_async_zfill<16, Cache::cg>(sk + key * kStride + part * 8, k + off, p >= 0 ? 16 : 0);
            cp_async_zfill<16, Cache::cg>(sv + key * kStride + part * 8, v + off, p >= 0 ? 16 : 0);
        }
        cp_commit();
        cp_wait<0>();
    } else if constexpr (Format == QsaKvFormat::K8V8) {
        // For K8V8, `pos[]` holds pre-resolved physical positions `(phys_page << 6) | off`.
        constexpr int kParts = kD / 16;                         // 16 codes per part
        constexpr int kLoads = kChunkKeys * kParts / kThreads;  // 4 per operand
        const std::uint8_t* planes_codes[2] = {static_cast<const std::uint8_t*>(cache.k),
                                               static_cast<const std::uint8_t*>(cache.v)};
        const __half* planes_scales[2]      = {static_cast<const __half*>(cache.k_scale),
                                               static_cast<const __half*>(cache.v_scale)};
        int4 codes[2][kLoads];
        if (thread < kChunkKeys) {
            const int pp = pos[thread];
            if (pp >= 0) {
                const std::int64_t si = phys_pos_fp8_scale_off<KvHeads>(pp, kv_head);
                kscale[thread]        = __half2float(planes_scales[0][si]);
                vscale[thread]        = __half2float(planes_scales[1][si]);
            } else {
                kscale[thread] = 0.0f;
                vscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * kThreads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const int pp   = pos[key];
                codes[operand][j] =
                    pp >= 0 ? load_vec<int4>(planes_codes[operand] +
                                             phys_pos_fp8_code_off<KvHeads>(pp, kv_head, part * 16))
                            : make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * kThreads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[operand][j]);
                unsigned h[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
                    h[i]                = load_vec<unsigned>(&value);
                }
                __half* dst = (operand == 0 ? sk : sv) + key * kStride + part * 16;
                store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
                store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
            }
        }
    } else {
        const auto* k_codes  = static_cast<const std::uint8_t*>(cache.k);
        const auto* k_scales = static_cast<const __half*>(cache.k_scale);
        const auto* v_codes  = static_cast<const std::uint8_t*>(cache.v);
        const auto* v_scales = static_cast<const std::uint8_t*>(cache.v_scale);
        constexpr int kKParts = kD / 16;  // 16 codes per part
        constexpr int kVParts = kD / 32;  // 32 codes (two groups) per part
        constexpr int kKLoads = kChunkKeys * kKParts / kThreads;  // 8
        constexpr int kVLoads = kChunkKeys * kVParts / kThreads;  // 4
        int4 kc[kKLoads];
        int4 vc[kVLoads];
        std::uint16_t vs[kVLoads];
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p, block_table);
                const int off  = p & kPagedKVPageMask;
                kscale[thread] = __half2float(k_scales[kv_cache_fp8_scale_index<Geometry>(page, kv_head, off)]);
            } else {
                kscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p, block_table);
                const int off  = p & kPagedKVPageMask;
                kc[j] = load_vec<int4>(k_codes + kv_cache_fp8_code_index<Geometry>(page, kv_head,
                                                                                   part * 16, off));
            } else {
                kc[j] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const int p    = pos[key];
            if (p >= 0) {
                const int page = paged_kv_physical_page(p, block_table);
                const int off  = p & kPagedKVPageMask;
                vc[j] = load_vec<int4>(v_codes + kv_cache_nvfp4_code_index<Geometry>(
                                                     page, kv_head, part * 32, off));
                vs[j] = load_vec<std::uint16_t>(v_scales + kv_cache_nvfp4_scale_index<Geometry>(
                                                               page, kv_head, part * 2, off));
            } else {
                vc[j] = make_int4(0, 0, 0, 0);
                vs[j] = 0;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const auto* codes = reinterpret_cast<const std::uint16_t*>(&kc[j]);
            unsigned h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 value = kv_cache_fp8_code2_to_half2(codes[i]);
                h[i]                = load_vec<unsigned>(&value);
            }
            __half* dst = sk + key * kStride + part * 16;
            store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
            store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(&vc[j]);
            const auto lo = kv_cache_nvfp4_dequant_f16x16(bytes, static_cast<std::uint8_t>(vs[j] & 0xff));
            const auto hi = kv_cache_nvfp4_dequant_f16x16(bytes + 8, static_cast<std::uint8_t>(vs[j] >> 8));
            __half* dst = sv + key * kStride + part * 32;
            store_vec(dst, lo.lo);
            store_vec(dst + 8, lo.hi);
            store_vec(dst + 16, hi.lo);
            store_vec(dst + 24, hi.hi);
        }
    }
    __syncthreads();
}

// Tree-aware chunk loader: positions p < p0 read from paged `cache` via `block_table`, while
// positions p >= p0 resolve to `tree->ancestors[token][p - p0]` inside 1-page `tree_kv`.
template <QsaKvFormat Format, int KvHeads>
__device__ __forceinline__ void load_chunk_tree(
    const KvPlanes& cache, const KvPlanes& tree_kv, const SpecTreeDesc* __restrict__ tree,
    int token, int p0, int kv_head, const int* pos, const std::int32_t* __restrict__ block_table,
    typename Elem<Format>::type* sk, typename Elem<Format>::type* sv, float* kscale, float* vscale,
    int thread) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    if constexpr (Format == QsaKvFormat::BF16) {
        const auto* k  = static_cast<const __nv_bfloat16*>(cache.k);
        const auto* v  = static_cast<const __nv_bfloat16*>(cache.v);
        const auto* tk = static_cast<const __nv_bfloat16*>(tree_kv.k);
        const auto* tv = static_cast<const __nv_bfloat16*>(tree_kv.v);
        constexpr int kParts = kD / 8;
#pragma unroll
        for (int j = 0; j < kChunkKeys * kParts / kThreads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kParts;
            const int part = idx % kParts;
            const int p    = pos[key];
            if (p >= 0) {
                if (p >= p0) {
                    const int src_u = static_cast<int>(tree->ancestors[token][p - p0]);
                    const std::int64_t off =
                        paged_kv_element_offset<kD, Geometry::kKvHeads>(0, kv_head, src_u, part * 8);
                    cp_async_zfill<16, Cache::cg>(sk + key * kStride + part * 8, tk + off, 16);
                    cp_async_zfill<16, Cache::cg>(sv + key * kStride + part * 8, tv + off, 16);
                } else {
                    const std::int64_t off = paged_kv_position_offset<kD, Geometry::kKvHeads>(
                        kv_head, p, part * 8, block_table);
                    cp_async_zfill<16, Cache::cg>(sk + key * kStride + part * 8, k + off, 16);
                    cp_async_zfill<16, Cache::cg>(sv + key * kStride + part * 8, v + off, 16);
                }
            } else {
                cp_async_zfill<16, Cache::cg>(sk + key * kStride + part * 8, k, 0);
                cp_async_zfill<16, Cache::cg>(sv + key * kStride + part * 8, v, 0);
            }
        }
        cp_commit();
        cp_wait<0>();
    } else if constexpr (Format == QsaKvFormat::K8V8) {
        constexpr int kParts = kD / 16;
        constexpr int kLoads = kChunkKeys * kParts / kThreads;
        const std::uint8_t* planes_codes[2]  = {static_cast<const std::uint8_t*>(cache.k),
                                                static_cast<const std::uint8_t*>(cache.v)};
        const __half* planes_scales[2]       = {static_cast<const __half*>(cache.k_scale),
                                                static_cast<const __half*>(cache.v_scale)};
        const std::uint8_t* tplanes_codes[2] = {static_cast<const std::uint8_t*>(tree_kv.k),
                                                static_cast<const std::uint8_t*>(tree_kv.v)};
        const __half* tplanes_scales[2]      = {static_cast<const __half*>(tree_kv.k_scale),
                                                static_cast<const __half*>(tree_kv.v_scale)};
        int4 codes[2][kLoads];
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                if (p >= p0) {
                    const int src_u       = static_cast<int>(tree->ancestors[token][p - p0]);
                    const std::int64_t si = kv_cache_fp8_scale_index<Geometry>(0, kv_head, src_u);
                    kscale[thread]        = __half2float(tplanes_scales[0][si]);
                    vscale[thread]        = __half2float(tplanes_scales[1][si]);
                } else {
                    const int page        = paged_kv_physical_page(p, block_table);
                    const int off         = p & kPagedKVPageMask;
                    const std::int64_t si = kv_cache_fp8_scale_index<Geometry>(page, kv_head, off);
                    kscale[thread]        = __half2float(planes_scales[0][si]);
                    vscale[thread]        = __half2float(planes_scales[1][si]);
                }
            } else {
                kscale[thread] = 0.0f;
                vscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * kThreads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const int p    = pos[key];
                if (p >= 0) {
                    if (p >= p0) {
                        const int src_u = static_cast<int>(tree->ancestors[token][p - p0]);
                        codes[operand][j] = load_vec<int4>(
                            tplanes_codes[operand] +
                            kv_cache_fp8_code_index<Geometry>(0, kv_head, part * 16, src_u));
                    } else {
                        const int page = paged_kv_physical_page(p, block_table);
                        const int off  = p & kPagedKVPageMask;
                        codes[operand][j] = load_vec<int4>(
                            planes_codes[operand] +
                            kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off));
                    }
                } else {
                    codes[operand][j] = make_int4(0, 0, 0, 0);
                }
            }
        }
#pragma unroll
        for (int operand = 0; operand < 2; ++operand) {
#pragma unroll
            for (int j = 0; j < kLoads; ++j) {
                const int idx  = thread + j * kThreads;
                const int key  = idx / kParts;
                const int part = idx % kParts;
                const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[operand][j]);
                unsigned h[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
                    h[i]                = load_vec<unsigned>(&value);
                }
                __half* dst = (operand == 0 ? sk : sv) + key * kStride + part * 16;
                store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
                store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
            }
        }
    } else {
        const auto* k_codes   = static_cast<const std::uint8_t*>(cache.k);
        const auto* k_scales  = static_cast<const __half*>(cache.k_scale);
        const auto* v_codes   = static_cast<const std::uint8_t*>(cache.v);
        const auto* v_scales  = static_cast<const std::uint8_t*>(cache.v_scale);
        const auto* tk_codes  = static_cast<const std::uint8_t*>(tree_kv.k);
        const auto* tk_scales = static_cast<const __half*>(tree_kv.k_scale);
        const auto* tv_codes  = static_cast<const std::uint8_t*>(tree_kv.v);
        const auto* tv_scales = static_cast<const std::uint8_t*>(tree_kv.v_scale);
        constexpr int kKParts = kD / 16;
        constexpr int kVParts = kD / 32;
        constexpr int kKLoads = kChunkKeys * kKParts / kThreads;
        constexpr int kVLoads = kChunkKeys * kVParts / kThreads;
        int4 kc[kKLoads];
        int4 vc[kVLoads];
        std::uint16_t vs[kVLoads];
        if (thread < kChunkKeys) {
            const int p = pos[thread];
            if (p >= 0) {
                if (p >= p0) {
                    const int src_u = static_cast<int>(tree->ancestors[token][p - p0]);
                    kscale[thread] =
                        __half2float(tk_scales[kv_cache_fp8_scale_index<Geometry>(0, kv_head, src_u)]);
                } else {
                    const int page = paged_kv_physical_page(p, block_table);
                    const int off  = p & kPagedKVPageMask;
                    kscale[thread] =
                        __half2float(k_scales[kv_cache_fp8_scale_index<Geometry>(page, kv_head, off)]);
                }
            } else {
                kscale[thread] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const int p    = pos[key];
            if (p >= 0) {
                if (p >= p0) {
                    const int src_u = static_cast<int>(tree->ancestors[token][p - p0]);
                    kc[j] = load_vec<int4>(
                        tk_codes + kv_cache_fp8_code_index<Geometry>(0, kv_head, part * 16, src_u));
                } else {
                    const int page = paged_kv_physical_page(p, block_table);
                    const int off  = p & kPagedKVPageMask;
                    kc[j] = load_vec<int4>(
                        k_codes + kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off));
                }
            } else {
                kc[j] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const int p    = pos[key];
            if (p >= 0) {
                if (p >= p0) {
                    const int src_u = static_cast<int>(tree->ancestors[token][p - p0]);
                    vc[j] = load_vec<int4>(
                        tv_codes + kv_cache_nvfp4_code_index<Geometry>(0, kv_head, part * 32, src_u));
                    vs[j] = load_vec<std::uint16_t>(
                        tv_scales + kv_cache_nvfp4_scale_index<Geometry>(0, kv_head, part * 2, src_u));
                } else {
                    const int page = paged_kv_physical_page(p, block_table);
                    const int off  = p & kPagedKVPageMask;
                    vc[j] = load_vec<int4>(
                        v_codes + kv_cache_nvfp4_code_index<Geometry>(page, kv_head, part * 32, off));
                    vs[j] = load_vec<std::uint16_t>(
                        v_scales + kv_cache_nvfp4_scale_index<Geometry>(page, kv_head, part * 2, off));
                }
            } else {
                vc[j] = make_int4(0, 0, 0, 0);
                vs[j] = 0;
            }
        }
#pragma unroll
        for (int j = 0; j < kKLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kKParts;
            const int part = idx % kKParts;
            const auto* codes = reinterpret_cast<const std::uint16_t*>(&kc[j]);
            unsigned h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 value = kv_cache_fp8_code2_to_half2(codes[i]);
                h[i]                = load_vec<unsigned>(&value);
            }
            __half* dst = sk + key * kStride + part * 16;
            store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
            store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
        }
#pragma unroll
        for (int j = 0; j < kVLoads; ++j) {
            const int idx  = thread + j * kThreads;
            const int key  = idx / kVParts;
            const int part = idx % kVParts;
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(&vc[j]);
            const auto lo = kv_cache_nvfp4_dequant_f16x16(bytes, static_cast<std::uint8_t>(vs[j] & 0xff));
            const auto hi = kv_cache_nvfp4_dequant_f16x16(bytes + 8, static_cast<std::uint8_t>(vs[j] >> 8));
            __half* dst = sv + key * kStride + part * 32;
            store_vec(dst, lo.lo);
            store_vec(dst + 8, lo.hi);
            store_vec(dst + 16, hi.lo);
            store_vec(dst + 24, hi.hi);
        }
    }
    __syncthreads();
}


// Single-operand K8V8 gather into sKV (reuses 16 registers and 16.9 KiB SMEM across K and V).
template <bool IsK, int KvHeads>
__device__ __forceinline__ void load_k8v8_half(const KvPlanes& cache, int kv_head, const int* pos,
                                               const std::int32_t* __restrict__ block_table,
                                               __half* dst_smem, float* scale_smem, int thread) {
    using Geometry       = qsa::TpGeometry<KvHeads>;
    constexpr int kParts = kD / 16;                         // 16 codes per part
    constexpr int kLoads = kChunkKeys * kParts / kThreads;  // 4 per thread
    const auto* codes_plane  = static_cast<const std::uint8_t*>(IsK ? cache.k : cache.v);
    const auto* scales_plane = static_cast<const __half*>(IsK ? cache.k_scale : cache.v_scale);
    if (thread < kChunkKeys) {
        const int p = pos[thread];
        if (p >= 0) {
            const int page = paged_kv_physical_page(p, block_table);
            const int off  = p & kPagedKVPageMask;
            scale_smem[thread] =
                __half2float(scales_plane[kv_cache_fp8_scale_index<Geometry>(page, kv_head, off)]);
        } else {
            scale_smem[thread] = 0.0f;
        }
    }
    int4 codes[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const int p    = pos[key];
        if (p >= 0) {
            const int page = paged_kv_physical_page(p, block_table);
            const int off  = p & kPagedKVPageMask;
            codes[j] = load_vec<int4>(
                codes_plane + kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off));
        } else {
            codes[j] = make_int4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const auto* c2 = reinterpret_cast<const std::uint16_t*>(&codes[j]);
        unsigned h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 value = kv_cache_fp8_code2_to_half2(c2[i]);
            h[i]                = load_vec<unsigned>(&value);
        }
        __half* dst = dst_smem + key * kStride + part * 16;
        store_vec(dst, make_uint4(h[0], h[1], h[2], h[3]));
        store_vec(dst + 8, make_uint4(h[4], h[5], h[6], h[7]));
    }
    __syncthreads();
}

template <int KvHeads>
__device__ __forceinline__ void fetch_k8v8_v_scales(const KvPlanes& cache, int kv_head,
                                                    const int* pos,
                                                    const std::int32_t* __restrict__ block_table,
                                                    float* scale_smem, int thread) {
    using Geometry           = qsa::TpGeometry<KvHeads>;
    const auto* scales_plane = static_cast<const __half*>(cache.v_scale);
    if (thread < kChunkKeys) {
        const int p = pos[thread];
        if (p >= 0) {
            const int page = paged_kv_physical_page(p, block_table);
            const int off  = p & kPagedKVPageMask;
            scale_smem[thread] =
                __half2float(scales_plane[kv_cache_fp8_scale_index<Geometry>(page, kv_head, off)]);
        } else {
            scale_smem[thread] = 0.0f;
        }
    }
}

template <int KvHeads>
__device__ __forceinline__ void fetch_k8v8_v_codes(const KvPlanes& cache, int kv_head,
                                                   const int* pos,
                                                   const std::int32_t* __restrict__ block_table,
                                                   int4 (&codes)[kChunkKeys * (kD / 16) / kThreads],
                                                   int thread) {
    using Geometry          = qsa::TpGeometry<KvHeads>;
    constexpr int kParts    = kD / 16;
    constexpr int kLoads    = kChunkKeys * kParts / kThreads;
    const auto* codes_plane = static_cast<const std::uint8_t*>(cache.v);
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * kThreads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const int p    = pos[key];
        if (p >= 0) {
            const int page = paged_kv_physical_page(p, block_table);
            const int off  = p & kPagedKVPageMask;
            codes[j] = load_vec<int4>(
                codes_plane + kv_cache_fp8_code_index<Geometry>(page, kv_head, part * 16, off));
        } else {
            codes[j] = make_int4(0, 0, 0, 0);
        }
    }
}

// Unused K8V8 single-operand unpack helper removed (superseded by unpack_k8v8_codes_n).


// Final output of one query-head row held as values[r] = dim lane + 32 r (already normalized,
// in the cache basis): inverse Hadamard for K8V4/K8V8, gate, BF16 store.
template <QsaKvFormat Format, int KvHeads>
__device__ __forceinline__ void store_output_row(float (&values)[8], int token, int head,
                                                 const __nv_bfloat16* __restrict__ qkv,
                                                 __nv_bfloat16* __restrict__ out, int lane) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
    const __nv_bfloat16* gate =
        qkv + static_cast<std::int64_t>(token) * Geometry::kQkvLd + head * 2 * kD + kD;
    __nv_bfloat16* dst = out + static_cast<std::int64_t>(token) * Geometry::kOutLd + head * kD;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        dst[d]      = __float2bfloat16_rn(values[r] * sigmoid(__bfloat162float(gate[d])));
    }
}

template <QsaKvFormat Format, int KvHeads, bool Split, bool TreeMode = false>
__global__ __launch_bounds__(kThreads, 2) void qsa_attention_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t tokens_per_seq, std::int32_t splits,
    float* __restrict__ part_o, float* __restrict__ part_ml, __nv_bfloat16* __restrict__ out,
    KvPlanes tree_kv = {}, const SpecTreeDesc* __restrict__ tree = nullptr) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    using E        = Elem<Format>;
    using T        = typename E::type;
    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq        = reinterpret_cast<T*>(smem + SharedLayout::q);
    T* sk        = reinterpret_cast<T*>(smem + SharedLayout::k);
    T* sv        = reinterpret_cast<T*>(smem + SharedLayout::v);
    float* ss    = reinterpret_cast<float*>(smem + SharedLayout::s);
    T* sp        = reinterpret_cast<T*>(smem + SharedLayout::p);
    T* sp_lo     = reinterpret_cast<T*>(smem + SharedLayout::p_lo);
    int* spos    = reinterpret_cast<int*>(smem + SharedLayout::pos);
    float* salpha = reinterpret_cast<float*>(smem + SharedLayout::alpha);
    float* sl    = reinterpret_cast<float*>(smem + SharedLayout::l);
    float* skscale = reinterpret_cast<float*>(smem + SharedLayout::kscale);
    float* svscale = reinterpret_cast<float*>(smem + SharedLayout::vscale);
    float* su_cur  = reinterpret_cast<float*>(smem + SharedLayout::u_cur);

    // Programmatic dependent (pdl.cuh): everything it reads comes from earlier kernels.
    pdl_trigger();
    pdl_wait();
    q = pdl_coherent(q);
    qkv = pdl_coherent(qkv);
    if (selected != nullptr) selected = pdl_coherent(selected);
    if (counts != nullptr) counts = pdl_coherent(counts);
    if constexpr (TreeMode) { tree = pdl_coherent(tree); }
    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int split   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int token   = static_cast<int>(blockIdx.z);
    const int g       = lane >> 2;
    const int c       = lane & 3;
    const std::int64_t unit =
        (static_cast<std::int64_t>(token) * Geometry::kKvHeads + kv_head) * splits + split;

    const std::int32_t pos = positions[token];
    if (pos < 0) {
        if constexpr (Split) {
            if (thread < qsa::kGroup) {
                part_ml[(unit * qsa::kGroup + thread) * 2]     = -INFINITY;
                part_ml[(unit * qsa::kGroup + thread) * 2 + 1] = 0.0f;
            }
        } else {
            for (int row = warp; row < qsa::kGroup; row += kWarps) {
                __nv_bfloat16* dst = out + static_cast<std::int64_t>(token) * Geometry::kOutLd +
                                     (kv_head * qsa::kGroup + row) * kD;
#pragma unroll
                for (int r = 0; r < 8; ++r) dst[lane + 32 * r] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const std::int32_t* seq_bt =
        (block_tables != nullptr && max_pages_per_seq > 0 && tokens_per_seq > 0)
            ? (block_tables + static_cast<std::int64_t>(token / tokens_per_seq) * max_pages_per_seq)
            : block_tables;

    const KeyList list = make_key_list(pos, counts != nullptr ? counts[token] : 0);
    const std::int32_t* sel =
        selected != nullptr ? (selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks)
                            : nullptr;
    const int chunks        = (list.keys + kChunkKeys - 1) / kChunkKeys;
    const int per_split     = (chunks + splits - 1) / splits;
    const int chunk_begin   = split * per_split;
    const int chunk_end     = min(chunks, chunk_begin + per_split);

    if constexpr (Split) {
        if (chunk_begin >= chunk_end) {  // no keys: publish empty ml; merge skips part_o
            if (thread < qsa::kGroup) {
                part_ml[(unit * qsa::kGroup + thread) * 2]     = -INFINITY;
                part_ml[(unit * qsa::kGroup + thread) * 2 + 1] = 0.0f;
            }
            return;
        }
    }

    T* sq_lo = sk;
    for (int row = warp; row < kRows; row += kWarps) {
        float values[8];
        if (row < qsa::kGroup) {
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(token) * Geometry::kHeads +
                     kv_head * qsa::kGroup + row) *
                        kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const T hi = E::from_float(values[r]);
            sq[row * kStride + lane + 32 * r] = hi;
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                sq_lo[row * kStride + lane + 32 * r] = E::from_float(values[r] - E::to_float(hi));
            }
        }
    }
    __syncthreads();
    constexpr int kQRegs = kHalfGroup ? 2 : 4;
    unsigned qa[kD / 16][kQRegs];
    unsigned ql[(kRotated<Format> && kSplitHiLo<Format>) ? kD / 16 : 1][kQRegs];
#pragma unroll
    for (int ks = 0; ks < kD / 16; ++ks) {
        if constexpr (kHalfGroup) {
            const int offset = (lane & 7) * kStride + ks * 16 + ((lane >> 3) & 1) * 8;
            ldmatrix_x2(qa[ks][0], qa[ks][1], smem_addr(sq + offset));
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                ldmatrix_x2(ql[ks][0], ql[ks][1], smem_addr(sq_lo + offset));
            }
        } else {
            const int offset = (lane & 15) * kStride + ks * 16 + (lane >> 4) * 8;
            ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], smem_addr(sq + offset));
            if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                ldmatrix_x4(ql[ks][0], ql[ks][1], ql[ks][2], ql[ks][3], smem_addr(sq_lo + offset));
            }
        }
    }

    float o[8][kHalfGroup ? 2 : 4] = {};
    // Softmax row state, owned by the 8 threads of row thread >> 3.
    const int srow = thread >> 3;
    const int ssub = thread & 7;
    float m_run    = -INFINITY;
    float l_run    = 0.0f;
    // K8V8: O is accumulated in units of u_run (V = code * per-key scale; P carries scale / u).
    float u_run    = 1.0f;

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        const int key_base = chunk * kChunkKeys;
        const int valid    = min(kChunkKeys, list.keys - key_base);
        __syncthreads();  // previous chunk's PV reads of sv/sp are done
        if (thread < kChunkKeys) {
            const int p = thread < valid ? list.position(sel, key_base + thread) : -1;
            spos[thread] =
                (!TreeMode && Format == QsaKvFormat::K8V8 && p >= 0)
                    ? resolve_kv_phys_pos(p, seq_bt)
                    : p;
        }
        __syncthreads();
        if constexpr (TreeMode) {
            load_chunk_tree<Format, KvHeads>(cache, tree_kv, tree, token, tree->pos0, kv_head, spos,
                                             seq_bt, sk, sv, skscale, svscale, thread);
        } else {
            load_chunk<Format, KvHeads>(cache, kv_head, spos, seq_bt, sk, sv, skscale, svscale,
                                        thread);
        }

        // S = Q K^T for this warp's 8 keys (one n-tile; one x4 ldmatrix covers two k-steps).
        {
            float acc[kHalfGroup ? 2 : 4] = {};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ks += 2) {
                const int key = warp * 8 + (lane & 7);
                const int col = ks * 16 + (lane >> 3) * 8;
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                if constexpr (kHalfGroup) {
                    E::mma_half(acc, qa[ks], b0, b1);
                    E::mma_half(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                        E::mma_half(acc, ql[ks], b0, b1);
                        E::mma_half(acc, ql[ks + 1], b2, b3);
                    }
                } else {
                    E::mma(acc, qa[ks], b0, b1);
                    E::mma(acc, qa[ks + 1], b2, b3);
                    if constexpr (kRotated<Format> && kSplitHiLo<Format>) {
                        E::mma(acc, ql[ks], b0, b1);
                        E::mma(acc, ql[ks + 1], b2, b3);
                    }
                }
            }
            const int key = warp * 8 + 2 * c;
            float scale0 = kScaleLog2, scale1 = kScaleLog2;
            if constexpr (kRotated<Format>) {
                scale0 *= skscale[key];
                scale1 *= skscale[key + 1];
            }
            const float s0 = key < valid ? acc[0] * scale0 : -INFINITY;
            const float s1 = key + 1 < valid ? acc[1] * scale1 : -INFINITY;
            store_vec(ss + g * kSStride + key, make_float2(s0, s1));
            if constexpr (!kHalfGroup) {
                const float s2 = key < valid ? acc[2] * scale0 : -INFINITY;
                const float s3 = key + 1 < valid ? acc[3] * scale1 : -INFINITY;
                store_vec(ss + (g + 8) * kSStride + key, make_float2(s2, s3));
            }
        }
        __syncthreads();

        // Online softmax over the chunk: 8 threads per row, 4 keys each. Warps with srow >= kGroup
        // are padded zero rows and skip all softmax/exp2f/pack work uniformly (no warp divergence).
        if (srow < qsa::kGroup) {
            const float4 a = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);  // finite: every chunk has a valid key
            const float alpha = exp2f(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = exp2f(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            // P = hi + lo carries the probabilities to ~2^-17 (bf16) / ~2^-22 (fp16) through the MMA.
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                // Fold each key's V scale into its probability, relative to the chunk's largest
                // scale u, so the FP16 halves stay in [0, 1]; rescale O from the old unit to u.
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;  // all-zero V rows: every scaled probability is 0
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] / u;
                alpha_out = alpha * (u_run / u);
                u_run     = u;
            }
            const unsigned hi[2] = {E::pack(p[0], p[1]), E::pack(p[2], p[3])};
            store_vec(sp + srow * kPStride + ssub * 4, make_uint2(hi[0], hi[1]));
            if constexpr (kSplitHiLo<Format>) {
                const float2 h0 = E::unpack(hi[0]);
                const float2 h1 = E::unpack(hi[1]);
                store_vec(sp_lo + srow * kPStride + ssub * 4,
                          make_uint2(E::pack(p[0] - h0.x, p[1] - h0.y), E::pack(p[2] - h1.x, p[3] - h1.y)));
            }
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        // O = alpha * O + P V for this warp's 64 dims.
        {
            const float alpha0 = salpha[g];
            const float alpha1 = !kHalfGroup ? salpha[g + 8] : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
            }
#pragma unroll
            for (int kk = 0; kk < kChunkKeys / 16; ++kk) {
                unsigned pa[kQRegs], pl[kQRegs];
                if constexpr (kHalfGroup) {
                    const int offset = (lane & 7) * kPStride + kk * 16 + ((lane >> 3) & 1) * 8;
                    ldmatrix_x2(pa[0], pa[1], smem_addr(sp + offset));
                    if constexpr (kSplitHiLo<Format>) ldmatrix_x2(pl[0], pl[1], smem_addr(sp_lo + offset));
                } else {
                    const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                    ldmatrix_x4(pa[0], pa[1], pa[2], pa[3], smem_addr(sp + offset));
                    if constexpr (kSplitHiLo<Format>) ldmatrix_x4(pl[0], pl[1], pl[2], pl[3], smem_addr(sp_lo + offset));
                }
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int key = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                    const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kStride + dim));
                    if constexpr (kHalfGroup) {
                        E::mma_half(o[2 * np], pa, b0, b1);
                        E::mma_half(o[2 * np + 1], pa, b2, b3);
                        if constexpr (kSplitHiLo<Format>) {
                            E::mma_half(o[2 * np], pl, b0, b1);
                            E::mma_half(o[2 * np + 1], pl, b2, b3);
                        }
                    } else {
                        E::mma(o[2 * np], pa, b0, b1);
                        E::mma(o[2 * np + 1], pa, b2, b3);
                        if constexpr (kSplitHiLo<Format>) {
                            E::mma(o[2 * np], pl, b0, b1);
                            E::mma(o[2 * np + 1], pl, b2, b3);
                        }
                    }
                }
            }
        }
    }

    if constexpr (Split) {
        if (ssub == 0 && srow < qsa::kGroup) {
            part_ml[(unit * qsa::kGroup + srow) * 2]     = m_run;
            part_ml[(unit * qsa::kGroup + srow) * 2 + 1] = l_run;
        }
        float* dst = part_o + unit * qsa::kGroup * kD;
        if constexpr (Format == QsaKvFormat::K8V8) {
            const float u_final = *su_cur;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= u_final;
                o[nt][1] *= u_final;
                if constexpr (!kHalfGroup) {
                    o[nt][2] *= u_final;
                    o[nt][3] *= u_final;
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim = warp * 64 + nt * 8 + 2 * c;
            if (g < qsa::kGroup) store_vec(dst + g * kD + dim, make_float2(o[nt][0], o[nt][1]));
            if constexpr (!kHalfGroup) {
                if (g + 8 < qsa::kGroup) store_vec(dst + (g + 8) * kD + dim, make_float2(o[nt][2], o[nt][3]));
            }
        }
    } else {
        if (ssub == 0 && srow < qsa::kGroup) sl[srow] = l_run;
        __syncthreads();  // all PV reads of sk/sv done; sl visible
        float* so = reinterpret_cast<float*>(sk);
        float inv0 = 1.0f / sl[g];
        float inv1 = !kHalfGroup ? (1.0f / sl[g + 8]) : 0.0f;
        if constexpr (Format == QsaKvFormat::K8V8) {
            const float u_final = *su_cur;
            inv0 = u_final / sl[g];
            if constexpr (!kHalfGroup) inv1 = u_final / sl[g + 8];
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim = warp * 64 + nt * 8 + 2 * c;
            store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
            if constexpr (!kHalfGroup) {
                store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
            }
        }
        __syncthreads();
        for (int row = warp; row < qsa::kGroup; row += kWarps) {
            float values[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
            store_output_row<Format, KvHeads>(values, token, kv_head * qsa::kGroup + row, qkv, out,
                                              lane);
        }
    }
}


// 2-query sorted-union prefill kernel for quantized K8V8/K8V4 when kGroup <= 8 (kHalfGroup):
// packs two consecutive queries (t0, t1) into rows 0..7 and 8..15 of each m16n8k16 MMA so both
// halves of the Tensor Core tile are active and overlapping 4-token KV blocks are loaded and
// dequantized once. Every query attends to its exact top-512 block set plus causal tail.
struct PairSharedLayout {
    static constexpr int kPairRows = 16;
    static constexpr int q         = 0;
    static constexpr int k         = q + kPairRows * kStride * 2;       // 8448
    static constexpr int v_k8v4    = k + kChunkKeys * kStride * 2;      // K8V4 keeps separate V
    static constexpr int s         = k + kChunkKeys * kStride * 2;      // +16896 (for K8V8)
    static constexpr int p         = s + kPairRows * kSStride * 4;      // +2304
    static constexpr int pos       = p + kPairRows * kPStride * 2;      // +1280
    static constexpr int mask      = pos + kChunkKeys * 4;              // +128
    static constexpr int alpha     = mask + kChunkKeys * 4;             // +128
    static constexpr int l         = alpha + kPairRows * 4;             // +64
    static constexpr int kscale    = l + kPairRows * 4;                 // +64
    static constexpr int vscale    = kscale + kChunkKeys * 4;           // +128
    static constexpr int u_cur     = vscale + kChunkKeys * 4;           // +128
    static constexpr int state     = u_cur + 4;                         // [i0, i1, count, b0_base]
    static constexpr int sel0      = ((state + 24) + 15) & ~15;         // 32-block cache
    static constexpr int sel1      = sel0 + 32 * 4;                     // 32-block cache
    static constexpr int qscale    = sel1 + 32 * 4;                     // per-row Holder L1 scale
    static constexpr int bytes_k8v8 = ((qscale + kPairRows * 4) + 15) & ~15;
    static constexpr int bytes      = bytes_k8v8 + kChunkKeys * kStride * 2;
};
static_assert(PairSharedLayout::kPairRows * kOStride * 4 <= kChunkKeys * kStride * 2,
              "pair output staging reuses sK");

// Pipelined 64-key 2-query K8V8 layout:
// - qa[16][4] is held in registers after prologue, so sq aliases sk/sv/so (saves 8.4 KiB SMEM and
//   eliminates 100% of sq ldmatrix_x4 SMEM reads inside the main attention loop).
// - sphys/smask/skscale are double-buffered so K[next] loads hide behind PV[cur] MMA while V[cur]
//   loads hide behind QK^T[cur] MMA using the exact same `int4 kv_codes` register array.
// - Physical page lookup happens once per 4-token block during merge instead of per-thread/per-load.
constexpr int kPairK8V8LongChunkKeys  = 64;
constexpr int kPairK8V8ShortChunkKeys = 32;
constexpr int kPairK8V8LongMinTokens  = 64;

template <int ChunkKeys>
struct PairK8V8SharedLayout {
    static constexpr int kPairRows    = 16;
    static constexpr int kPairSStride = ChunkKeys + 4;
    static constexpr int kPairPStride = ChunkKeys + 8;
    static constexpr int kv           = 0;                                // aliases sq, sk, sv, so
    static constexpr int s            = kv + ChunkKeys * kStride * 2;     // 33792 (64) / 16896 (32)
    static constexpr int p            = s + kPairRows * kPairSStride * 4;
    static constexpr int phys         = p + kPairRows * kPairPStride * 2;
    static constexpr int mask         = phys + 2 * ChunkKeys * 4;
    static constexpr int kscale       = mask + 2 * ChunkKeys * 4;
    static constexpr int vscale       = kscale + 2 * ChunkKeys * 4;
    static constexpr int alpha        = vscale + ChunkKeys * 4;
    static constexpr int l            = alpha + kPairRows * 4;
    static constexpr int qscale       = l + kPairRows * 4;
    static constexpr int u_cur        = qscale + kPairRows * 4;
    static constexpr int state        = u_cur + 4;                        // [i0, i1, n0, n1]
    static constexpr int bytes        = ((state + 16) + 15) & ~15;        // 42464 B (64) / 21584 B (32)
};
static_assert(16 * kStride * 2 <= kPairK8V8ShortChunkKeys * kStride * 2, "sq fits in sk");
static_assert(16 * kOStride * 4 <= kPairK8V8ShortChunkKeys * kStride * 2, "so fits in sk");

template <bool IsK, int KvHeads, int ChunkKeys>
__device__ __forceinline__ void fetch_k8v8_scales_phys(const KvPlanes& cache, int kv_head,
                                                       const int* phys_pos, float* scale_smem,
                                                       int thread) {
    const auto* scales_plane = static_cast<const __half*>(IsK ? cache.k_scale : cache.v_scale);
    if (thread < ChunkKeys) {
        const int pp = phys_pos[thread];
        scale_smem[thread] =
            pp >= 0 ? __half2float(scales_plane[phys_pos_fp8_scale_off<KvHeads>(pp, kv_head)])
                    : 0.0f;
    }
}

template <bool IsK, int KvHeads, int ChunkKeys, int Threads = kThreads>
__device__ __forceinline__ void fetch_k8v8_codes_phys(
    const KvPlanes& cache, int kv_head, const int* phys_pos,
    int4 (&codes)[ChunkKeys * (kD / 16) / Threads], int thread) {
    constexpr int kParts    = kD / 16;
    constexpr int kLoads    = ChunkKeys * kParts / Threads;
    const auto* codes_plane = static_cast<const std::uint8_t*>(IsK ? cache.k : cache.v);
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx  = thread + j * Threads;
        const int key  = idx / kParts;
        const int part = idx % kParts;
        const int pp   = phys_pos[key];
        codes[j]       = pp >= 0 ? load_vec<int4>(codes_plane +
                                                  phys_pos_fp8_code_off<KvHeads>(pp, kv_head, part * 16))
                                 : make_int4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ unsigned fp8x2_to_f16x2_bits(std::uint16_t storage) {
    const __half2 h = kv_cache_fp8_code2_to_half2(storage);
    unsigned bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

template <int ChunkKeys, int Threads = kThreads>
__device__ __forceinline__ void unpack_k8v8_codes_n(
    const int4 (&codes)[ChunkKeys * (kD / 16) / Threads], __half* dst_smem, int thread) {
    constexpr int kParts = kD / 16;
    constexpr int kLoads = ChunkKeys * kParts / Threads;
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int idx     = thread + j * Threads;
        const int key     = idx / kParts;
        const int part    = idx % kParts;
        const unsigned w0 = static_cast<unsigned>(codes[j].x);
        const unsigned w1 = static_cast<unsigned>(codes[j].y);
        const unsigned w2 = static_cast<unsigned>(codes[j].z);
        const unsigned w3 = static_cast<unsigned>(codes[j].w);
        const unsigned h0 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w0 & 0xffffu));
        const unsigned h1 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w0 >> 16));
        const unsigned h2 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w1 & 0xffffu));
        const unsigned h3 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w1 >> 16));
        const unsigned h4 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w2 & 0xffffu));
        const unsigned h5 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w2 >> 16));
        const unsigned h6 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w3 & 0xffffu));
        const unsigned h7 = fp8x2_to_f16x2_bits(static_cast<std::uint16_t>(w3 >> 16));
        __half* dst       = dst_smem + key * kStride + part * 16;
        // Alternate store order on bit 2 of `part` so 8-lane quarters hit all 32 SMEM banks with
        // zero bank conflicts on 128-bit stores (instead of 2-way conflict between lane l and l+4).
        const uint4 lo    = make_uint4(h0, h1, h2, h3);
        const uint4 hi    = make_uint4(h4, h5, h6, h7);
        const bool swap   = (part & 4) != 0;
        store_vec(dst + (swap ? 8 : 0), swap ? hi : lo);
        store_vec(dst + (swap ? 0 : 8), swap ? lo : hi);
    }
}

template <int ChunkKeys>
__device__ __forceinline__ void merge_chunk_phys(
    bool both_dense, int dense_base, int dense_total, int p0, int p1, bool has_t1,
    const KeyList& list0, const KeyList& list1, const std::int32_t* __restrict__ sel0,
    const std::int32_t* __restrict__ sel1, const std::int32_t* __restrict__ block_table,
    int* sphys_dst, int* smask_dst, int* sstate, int buf_idx, int thread) {
    if (both_dense) {
        if (thread == 0) {
            sstate[2 + buf_idx] =
                dense_base < dense_total ? min(ChunkKeys, dense_total - dense_base) : 0;
        }
        if (dense_base < dense_total && thread < ChunkKeys) {
            const int pos = dense_base + thread;
            if (pos < dense_total) {
                sphys_dst[thread] = resolve_kv_phys_pos(pos, block_table);
                smask_dst[thread] = (pos <= p0 ? 1 : 0) | ((has_t1 && pos <= p1) ? 2 : 0);
            } else {
                sphys_dst[thread] = -1;
                smask_dst[thread] = 0;
            }
        }
        return;
    }
    if (thread != 0) return;
    int i0 = sstate[0];
    int i1 = sstate[1];
    auto pos0 = [&](int i) {
        if (!list0.dense && i < list0.selected_keys) {
            return __ldg(&sel0[i >> 2]) * qsa::kBlock + (i & 3);
        }
        return list0.position(sel0, i);
    };
    auto pos1 = [&](int i) {
        if (!list1.dense && i < list1.selected_keys) {
            return __ldg(&sel1[i >> 2]) * qsa::kBlock + (i & 3);
        }
        return list1.position(sel1, i);
    };
    int n = 0;
    while (n + qsa::kBlock <= ChunkKeys &&
           ((!list0.dense && i0 < list0.selected_keys) ||
            (has_t1 && !list1.dense && i1 < list1.selected_keys))) {
        const int k0    = i0 < list0.keys ? pos0(i0) : INT_MAX;
        const int k1    = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
        const bool blk0 = !list0.dense && i0 < list0.selected_keys && ((i0 & 3) == 0);
        const bool blk1 = has_t1 && !list1.dense && i1 < list1.selected_keys && ((i1 & 3) == 0);
        if (k0 < k1 && blk0 && (k0 + 3 < k1)) {
            const int pp0 = resolve_kv_phys_pos(k0, block_table);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sphys_dst[n + j] = pp0 + j;
                smask_dst[n + j] = 1;
            }
            i0 += 4;
            n += 4;
        } else if (k1 < k0 && blk1 && (k1 + 3 < k0)) {
            const int pp1 = resolve_kv_phys_pos(k1, block_table);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sphys_dst[n + j] = pp1 + j;
                smask_dst[n + j] = 2;
            }
            i1 += 4;
            n += 4;
        } else if (k0 == k1 && blk0 && blk1) {
            const int pp0 = resolve_kv_phys_pos(k0, block_table);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sphys_dst[n + j] = pp0 + j;
                smask_dst[n + j] = 3;
            }
            i0 += 4;
            i1 += 4;
            n += 4;
        } else {
            const int km = k0 < k1 ? k0 : k1;
            int mk       = 0;
            if (k0 == km) { mk |= 1; ++i0; }
            if (k1 == km) { mk |= 2; ++i1; }
            sphys_dst[n] = resolve_kv_phys_pos(km, block_table);
            smask_dst[n] = mk;
            ++n;
        }
    }
    while (n < ChunkKeys) {
        const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
        const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
        if (k0 == INT_MAX && k1 == INT_MAX) break;
        const int km = k0 < k1 ? k0 : k1;
        int mk       = 0;
        if (k0 == km) { mk |= 1; ++i0; }
        if (k1 == km) { mk |= 2; ++i1; }
        sphys_dst[n] = resolve_kv_phys_pos(km, block_table);
        smask_dst[n] = mk;
        ++n;
    }
    for (int j = n; j < ChunkKeys; ++j) {
        sphys_dst[j] = -1;
        smask_dst[j] = 0;
    }
    sstate[0]           = i0;
    sstate[1]           = i1;
    sstate[2 + buf_idx] = n;
}

template <int KvHeads, int ChunkKeys>
__device__ __forceinline__ void qsa_attention_pair_k8v8_body(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_table,
    int t0, int t1, bool has_t1, int kv_head, __nv_bfloat16* __restrict__ out,
    std::uint8_t* smem) {
    static_assert(kHalfGroup && (ChunkKeys == 32 || ChunkKeys == 64));
    using Geometry = qsa::TpGeometry<KvHeads>;
    using E        = Elem<QsaKvFormat::K8V8>;
    using Layout   = PairK8V8SharedLayout<ChunkKeys>;
    constexpr int kPairSStride = Layout::kPairSStride;
    constexpr int kPairPStride = Layout::kPairPStride;

    __half* skv       = reinterpret_cast<__half*>(smem + Layout::kv);
    float* ss         = reinterpret_cast<float*>(smem + Layout::s);
    __half* sp        = reinterpret_cast<__half*>(smem + Layout::p);
    int* sphys_base   = reinterpret_cast<int*>(smem + Layout::phys);
    int* smask_base   = reinterpret_cast<int*>(smem + Layout::mask);
    float* sksc_base  = reinterpret_cast<float*>(smem + Layout::kscale);
    float* svscale    = reinterpret_cast<float*>(smem + Layout::vscale);
    float* salpha     = reinterpret_cast<float*>(smem + Layout::alpha);
    float* sl         = reinterpret_cast<float*>(smem + Layout::l);
    float* sqscale    = reinterpret_cast<float*>(smem + Layout::qscale);
    float* su_cur     = reinterpret_cast<float*>(smem + Layout::u_cur);
    int* sstate       = reinterpret_cast<int*>(smem + Layout::state);

    const int thread = static_cast<int>(threadIdx.x);
    const int warp   = thread >> 5;
    const int lane   = thread & 31;
    const int g      = lane >> 2;
    const int c      = lane & 3;

    const std::int32_t p0 = positions[t0];
    const std::int32_t p1 = has_t1 ? positions[t1] : -1;
    const KeyList list0   = (p0 >= 0) ? make_key_list(p0, counts != nullptr ? counts[t0] : 0)
                                      : KeyList{0, 0, 0, true};
    const KeyList list1 =
        (has_t1 && p1 >= 0) ? make_key_list(p1, counts != nullptr ? counts[t1] : 0)
                            : KeyList{0, 0, 0, true};
    const std::int32_t* sel0 =
        selected != nullptr ? (selected + static_cast<std::int64_t>(t0) * qsa::kTopBlocks)
                            : nullptr;
    const std::int32_t* sel1 =
        (has_t1 && selected != nullptr)
            ? (selected + static_cast<std::int64_t>(t1) * qsa::kTopBlocks)
            : nullptr;
    const bool both_dense = list0.dense && list1.dense;
    const int dense_total = both_dense ? (max(p0, p1) + 1) : 0;

    // Prologue: transform Q into skv (temporarily holds sq), and merge chunk 0 in parallel.
    for (int row = warp; row < 16; row += kWarps) {
        const bool is_t1 = row >= 8;
        const int hrow   = row & 7;
        float values[8];
        if ((!is_t1 || has_t1) && hrow < qsa::kGroup) {
            const int tok = is_t1 ? t1 : t0;
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(tok) * Geometry::kHeads +
                     kv_head * qsa::kGroup + hrow) *
                        kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
        float l1 = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
        l1 = warp_sum(l1);
        const float q_sc    = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
        const float inv_qsc = 1.0f / q_sc;
        if (lane == 0) sqscale[row] = q_sc;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            skv[row * kStride + lane + 32 * r] = E::from_float(values[r] * inv_qsc);
        }
    }
    if (thread == 0) {
        *su_cur   = 1.0f;
        sstate[0] = 0;
        sstate[1] = 0;
        sstate[2] = 0;
        sstate[3] = 0;
    }
    merge_chunk_phys<ChunkKeys>(both_dense, 0, dense_total, p0, p1, has_t1, list0, list1, sel0,
                                sel1, block_table, sphys_base, smask_base, sstate, 0, thread);
    __syncthreads();

    float o[8][4]  = {};
    const int srow = thread >> 3;
    const int ssub = thread & 7;
    float m_run    = -INFINITY;
    float l_run    = 0.0f;
    float u_run    = 1.0f;

    if (sstate[2] > 0) {
        int4 kv_codes[ChunkKeys * (kD / 16) / kThreads];
        // Issue K[0] loads BEFORE loading qa[16][4] from SMEM to hide K[0] latency.
        fetch_k8v8_scales_phys<true, KvHeads, ChunkKeys>(cache, kv_head, sphys_base, sksc_base,
                                                         thread);
        fetch_k8v8_codes_phys<true, KvHeads, ChunkKeys>(cache, kv_head, sphys_base, kv_codes,
                                                        thread);

        // Load entire rotated, scaled Q into registers once (zero sq SMEM traffic in main loop).
        unsigned qa[kD / 16][4];
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int qrow = lane & 15;
            const int qsub = (lane >> 4) * 8;
            ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3],
                        smem_addr(skv + qrow * kStride + ks * 16 + qsub));
        }
        __syncthreads();  // all warps done reading sq from skv

        int cur        = 0;
        int dense_next = ChunkKeys;
        for (;;) {
            const int* sphys_cur  = sphys_base + cur * ChunkKeys;
            const int* smask_cur  = smask_base + cur * ChunkKeys;
            const float* sksc_cur = sksc_base + cur * ChunkKeys;

            // 1. Unpack prefetched K[cur] into sk (= skv).
            unpack_k8v8_codes_n<ChunkKeys>(kv_codes, skv, thread);
            __syncthreads();

            // 2. Issue V[cur] scales & codes BEFORE QK^T MMA to hide V DRAM latency.
            fetch_k8v8_scales_phys<false, KvHeads, ChunkKeys>(cache, kv_head, sphys_cur, svscale,
                                                              thread);
            fetch_k8v8_codes_phys<false, KvHeads, ChunkKeys>(cache, kv_head, sphys_cur, kv_codes,
                                                             thread);

            // 3. S = Q K^T (qa in registers, sk in SMEM).
            {
                constexpr int kWarpNTiles = ChunkKeys / 32;  // 2 for 64, 1 for 32
                float acc[kWarpNTiles][4] = {};
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned d[kWarpNTiles][2];
#pragma unroll
                    for (int ksub = 0; ksub < kD / 32; ksub += 2) {
                        const int ks  = half * (kD / 32) + ksub;
                        const int col = ks * 16 + (lane >> 3) * 8;
#pragma unroll
                        for (int nt = 0; nt < kWarpNTiles; ++nt) {
                            const int key = (warp * kWarpNTiles + nt) * 8 + (lane & 7);
                            unsigned b0, b1, b2, b3;
                            ldmatrix_x4(b0, b1, b2, b3, smem_addr(skv + key * kStride + col));
                            if (ksub == 0) {
                                mma_f16_f16acc(d[nt][0], d[nt][1], qa[ks][0], qa[ks][1], qa[ks][2],
                                               qa[ks][3], b0, b1);
                            } else {
                                mma_f16_f16acc(d[nt][0], d[nt][1], qa[ks][0], qa[ks][1], qa[ks][2],
                                               qa[ks][3], b0, b1, d[nt][0], d[nt][1]);
                            }
                            mma_f16_f16acc(d[nt][0], d[nt][1], qa[ks + 1][0], qa[ks + 1][1],
                                           qa[ks + 1][2], qa[ks + 1][3], b2, b3, d[nt][0],
                                           d[nt][1]);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < kWarpNTiles; ++nt) {
                        const float2 f0 = E::unpack(d[nt][0]);
                        const float2 f1 = E::unpack(d[nt][1]);
                        acc[nt][0] += f0.x;
                        acc[nt][1] += f0.y;
                        acc[nt][2] += f1.x;
                        acc[nt][3] += f1.y;
                    }
                }
                const float qs0 = sqscale[g];
                const float qs1 = sqscale[g + 8];
#pragma unroll
                for (int nt = 0; nt < kWarpNTiles; ++nt) {
                    const int key   = (warp * kWarpNTiles + nt) * 8 + 2 * c;
                    const float sc0 = kScaleLog2 * sksc_cur[key];
                    const float sc1 = kScaleLog2 * sksc_cur[key + 1];
                    const int m0    = smask_cur[key];
                    const int m1    = smask_cur[key + 1];
                    store_vec(ss + g * kPairSStride + key,
                              make_float2((m0 & 1) ? acc[nt][0] * (sc0 * qs0) : -INFINITY,
                                          (m1 & 1) ? acc[nt][1] * (sc1 * qs0) : -INFINITY));
                    store_vec(ss + (g + 8) * kPairSStride + key,
                              make_float2((m0 & 2) ? acc[nt][2] * (sc0 * qs1) : -INFINITY,
                                          (m1 & 2) ? acc[nt][3] * (sc1 * qs1) : -INFINITY));
                }
            }
            __syncthreads();

            // 4. Unpack V[cur] into sv (= skv), run Online Softmax, and merge next chunk.
            unpack_k8v8_codes_n<ChunkKeys>(kv_codes, skv, thread);
            {
                constexpr int kPerThread = ChunkKeys / 8;  // 8 for 64, 4 for 32
                float s_loc[kPerThread];
#pragma unroll
                for (int v = 0; v < kPerThread / 4; ++v) {
                    const float4 a =
                        load_vec<float4>(ss + srow * kPairSStride + ssub * kPerThread + v * 4);
                    s_loc[v * 4 + 0] = a.x;
                    s_loc[v * 4 + 1] = a.y;
                    s_loc[v * 4 + 2] = a.z;
                    s_loc[v * 4 + 3] = a.w;
                }
                float m_local = s_loc[0];
#pragma unroll
                for (int i = 1; i < kPerThread; ++i) m_local = fmaxf(m_local, s_loc[i]);
                m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
                m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
                m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
                const float m_new = fmaxf(m_run, m_local);
                const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
                float p[kPerThread];
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < kPerThread; ++i) {
                    p[i] = (s_loc[i] == -INFINITY) ? 0.0f : exp2_approx(s_loc[i] - m_new);
                    sum += p[i];
                }
                sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
                sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
                sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
                l_run        = l_run * alpha + sum;
                m_run        = m_new;
                float u_lane = svscale[lane];
                if constexpr (ChunkKeys == 64) {
                    u_lane = fmaxf(u_lane, svscale[lane + 32]);
                }
                float u = warp_max(u_lane);
                if (u == 0.0f) u = u_run;
                const float inv_u = 1.0f / u;
#pragma unroll
                for (int i = 0; i < kPerThread; ++i) {
                    p[i] *= svscale[ssub * kPerThread + i] * inv_u;
                }
                const float alpha_out = alpha * (u_run * inv_u);
                u_run                 = u;
#pragma unroll
                for (int v = 0; v < kPerThread / 4; ++v) {
                    store_vec(sp + srow * kPairPStride + ssub * kPerThread + v * 4,
                              make_uint2(E::pack(p[v * 4 + 0], p[v * 4 + 1]),
                                         E::pack(p[v * 4 + 2], p[v * 4 + 3])));
                }
                if (ssub == 0) salpha[srow] = alpha_out;
                if (thread == 0) *su_cur = u_run;
            }
            const int next     = cur ^ 1;
            int* sphys_next    = sphys_base + next * ChunkKeys;
            int* smask_next    = smask_base + next * ChunkKeys;
            float* sksc_next   = sksc_base + next * ChunkKeys;
            merge_chunk_phys<ChunkKeys>(both_dense, dense_next, dense_total, p0, p1, has_t1, list0,
                                        list1, sel0, sel1, block_table, sphys_next, smask_next,
                                        sstate, next, thread);
            dense_next += ChunkKeys;
            __syncthreads();

            // 5. Issue K[next] loads BEFORE PV MMA to hide K DRAM latency behind PV compute.
            const bool has_next = sstate[2 + next] > 0;
            if (has_next) {
                fetch_k8v8_scales_phys<true, KvHeads, ChunkKeys>(cache, kv_head, sphys_next,
                                                                 sksc_next, thread);
                fetch_k8v8_codes_phys<true, KvHeads, ChunkKeys>(cache, kv_head, sphys_next,
                                                                kv_codes, thread);
            }

            // 6. O = alpha * O + P V with 32-key FP32-fold cadence (identical accuracy to Chunk=32).
            {
                const float alpha0 = salpha[g];
                const float alpha1 = salpha[g + 8];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o[nt][0] *= alpha0;
                    o[nt][1] *= alpha0;
                    o[nt][2] *= alpha1;
                    o[nt][3] *= alpha1;
                }
                constexpr int kHalves = ChunkKeys / 32;  // 2 for 64, 1 for 32
#pragma unroll
                for (int half = 0; half < kHalves; ++half) {
                    unsigned d0[4], d1[4], d2[4], d3[4];
#pragma unroll
                    for (int ksub = 0; ksub < 2; ++ksub) {
                        const int kk     = half * 2 + ksub;
                        const int offset = (lane & 15) * kPairPStride + kk * 16 + (lane >> 4) * 8;
                        unsigned pa0, pa1, pa2, pa3;
                        ldmatrix_x4(pa0, pa1, pa2, pa3, smem_addr(sp + offset));
                        const int k0 = (lane & 7) + (((lane >> 3) & 1) << 3) + kk * 16;
#pragma unroll
                        for (int np = 0; np < 4; ++np) {
                            const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                            unsigned b0, b1, b2, b3;
                            ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(skv + k0 * kStride + dim));
                            if (ksub == 0) {
                                mma_f16_f16acc(d0[np], d1[np], pa0, pa1, pa2, pa3, b0, b1);
                                mma_f16_f16acc(d2[np], d3[np], pa0, pa1, pa2, pa3, b2, b3);
                            } else {
                                mma_f16_f16acc(d0[np], d1[np], pa0, pa1, pa2, pa3, b0, b1, d0[np],
                                               d1[np]);
                                mma_f16_f16acc(d2[np], d3[np], pa0, pa1, pa2, pa3, b2, b3, d2[np],
                                               d3[np]);
                            }
                        }
                    }
#pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        const float2 f0  = E::unpack(d0[np]), f1 = E::unpack(d1[np]);
                        const float2 f2  = E::unpack(d2[np]), f3 = E::unpack(d3[np]);
                        o[2 * np][0]     += f0.x;
                        o[2 * np][1]     += f0.y;
                        o[2 * np][2]     += f1.x;
                        o[2 * np][3]     += f1.y;
                        o[2 * np + 1][0] += f2.x;
                        o[2 * np + 1][1] += f2.y;
                        o[2 * np + 1][2] += f3.x;
                        o[2 * np + 1][3] += f3.y;
                    }
                }
            }

            if (!has_next) break;
            cur = next;
            __syncthreads();
        }
    }

    if (ssub == 0) sl[srow] = l_run;
    __syncthreads();
    float* so           = reinterpret_cast<float*>(skv);
    const float u_final = *su_cur;
    const float inv0    = sl[g] > 0.0f ? (u_final / sl[g]) : 0.0f;
    const float inv1    = (has_t1 && sl[g + 8] > 0.0f) ? (u_final / sl[g + 8]) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dim = warp * 64 + nt * 8 + 2 * c;
        store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
        if (has_t1) {
            store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
        }
    }
    __syncthreads();
    const int out_rows = has_t1 ? 16 : qsa::kGroup;
    for (int row = warp; row < out_rows; row += kWarps) {
        const int hrow = row & 7;
        if (hrow >= qsa::kGroup) continue;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
        store_output_row<QsaKvFormat::K8V8, KvHeads>(values, (row >= 8) ? t1 : t0,
                                                     kv_head * qsa::kGroup + hrow, qkv, out, lane);
    }
}

template <int KvHeads, int ChunkKeys>
__global__ __launch_bounds__(kThreads, ChunkKeys == 64 ? 2 : 3) void qsa_attention_pair_k8v8_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_table,
    std::int32_t tokens, __nv_bfloat16* __restrict__ out) {
    extern __shared__ __align__(16) std::uint8_t smem[];
    pdl_trigger();
    pdl_wait();
    q        = pdl_coherent(q);
    qkv      = pdl_coherent(qkv);
    if (selected != nullptr) selected = pdl_coherent(selected);
    if (counts != nullptr) counts = pdl_coherent(counts);
    const int t0      = static_cast<int>(blockIdx.x) * 2;
    const int t1      = t0 + 1;
    const bool has_t1 = t1 < tokens;
    const int kv_head = static_cast<int>(blockIdx.y);
    qsa_attention_pair_k8v8_body<KvHeads, ChunkKeys>(cache, q, qkv, positions, selected, counts,
                                                     block_table, t0, t1, has_t1, kv_head, out,
                                                     smem);
}

template <int KvHeads, int ChunkKeys>
__global__ __launch_bounds__(kThreads, ChunkKeys == 64 ? 2 : 3) void
    qsa_attention_pair_packed_k8v8_kernel(KvPlanes cache, const __nv_bfloat16* __restrict__ q,
                                          const __nv_bfloat16* __restrict__ qkv,
                                          const std::int32_t* __restrict__ positions,
                                          const std::int32_t* __restrict__ selected,
                                          const std::int32_t* __restrict__ counts,
                                          QsaPackedSeqTable table, __nv_bfloat16* __restrict__ out) {
    extern __shared__ __align__(16) std::uint8_t smem[];
    pdl_trigger();
    pdl_wait();
    q        = pdl_coherent(q);
    qkv      = pdl_coherent(qkv);
    if (selected != nullptr) selected = pdl_coherent(selected);
    if (counts != nullptr) counts = pdl_coherent(counts);
    const int seq = static_cast<int>(blockIdx.z);
    if (seq >= table.num_seqs) return;
    const QsaPackedSeqDesc desc = table.seqs[seq];
    const int local_t0          = static_cast<int>(blockIdx.x) * 2;
    if (local_t0 >= desc.length) return;
    const bool has_t1 = (local_t0 + 1) < desc.length;
    const int t0      = desc.offset + local_t0;
    const int t1      = t0 + 1;
    const int kv_head = static_cast<int>(blockIdx.y);
    qsa_attention_pair_k8v8_body<KvHeads, ChunkKeys>(cache, q, qkv, positions, selected, counts,
                                                     desc.block_table, t0, t1, has_t1, kv_head, out,
                                                     smem);
}

template <QsaKvFormat Format, int KvHeads>
__global__ __launch_bounds__(kThreads, Format == QsaKvFormat::K8V8 ? 3 : 2) void qsa_attention_pair_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_table,
    std::int32_t tokens, __nv_bfloat16* __restrict__ out) {
    static_assert(kHalfGroup && Format != QsaKvFormat::BF16);
    using Geometry = qsa::TpGeometry<KvHeads>;
    using E        = Elem<Format>;
    using T        = typename E::type;
    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq          = reinterpret_cast<T*>(smem + PairSharedLayout::q);
    T* sk          = reinterpret_cast<T*>(smem + PairSharedLayout::k);
    T* sv          = reinterpret_cast<T*>(smem + (Format == QsaKvFormat::K8V8 ? PairSharedLayout::k : PairSharedLayout::v_k8v4));
    constexpr int kExtra = Format == QsaKvFormat::K8V8 ? 0 : (kChunkKeys * kStride * 2);
    float* ss      = reinterpret_cast<float*>(smem + PairSharedLayout::s + kExtra);
    T* sp          = reinterpret_cast<T*>(smem + PairSharedLayout::p + kExtra);
    int* spos      = reinterpret_cast<int*>(smem + PairSharedLayout::pos + kExtra);
    int* smask     = reinterpret_cast<int*>(smem + PairSharedLayout::mask + kExtra);
    float* salpha  = reinterpret_cast<float*>(smem + PairSharedLayout::alpha + kExtra);
    float* sl      = reinterpret_cast<float*>(smem + PairSharedLayout::l + kExtra);
    float* skscale = reinterpret_cast<float*>(smem + PairSharedLayout::kscale + kExtra);
    float* svscale = reinterpret_cast<float*>(smem + PairSharedLayout::vscale + kExtra);
    float* su_cur  = reinterpret_cast<float*>(smem + PairSharedLayout::u_cur + kExtra);
    int* sstate    = reinterpret_cast<int*>(smem + PairSharedLayout::state + kExtra);
    int* ssel0     = reinterpret_cast<int*>(smem + PairSharedLayout::sel0 + kExtra);
    int* ssel1     = reinterpret_cast<int*>(smem + PairSharedLayout::sel1 + kExtra);
    float* sqscale = reinterpret_cast<float*>(smem + PairSharedLayout::qscale + kExtra);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int t0      = static_cast<int>(blockIdx.x) * 2;
    const int t1      = t0 + 1;
    const bool has_t1 = t1 < tokens;
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const std::int32_t p0    = positions[t0];
    const std::int32_t p1    = has_t1 ? positions[t1] : -1;
    const KeyList list0      = make_key_list(p0, counts != nullptr ? counts[t0] : 0);
    const KeyList list1 =
        has_t1 ? make_key_list(p1, counts != nullptr ? counts[t1] : 0) : KeyList{0, 0, 0, true};
    const std::int32_t* sel0 =
        selected != nullptr ? (selected + static_cast<std::int64_t>(t0) * qsa::kTopBlocks)
                            : nullptr;
    const std::int32_t* sel1 =
        (has_t1 && selected != nullptr)
            ? (selected + static_cast<std::int64_t>(t1) * qsa::kTopBlocks)
            : nullptr;
    const bool both_dense    = list0.dense && list1.dense;

    for (int row = warp; row < 16; row += kWarps) {
        const bool is_t1 = row >= 8;
        const int hrow   = row & 7;
        float values[8];
        if ((!is_t1 || has_t1) && hrow < qsa::kGroup) {
            const int tok = is_t1 ? t1 : t0;
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(tok) * Geometry::kHeads +
                     kv_head * qsa::kGroup + hrow) *
                        kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
        float q_sc = 1.0f;
        if constexpr (Format == QsaKvFormat::K8V8 || Format == QsaKvFormat::K8V4) {
            float l1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
            l1 = warp_sum(l1);
            // Keys are raw E4M3 codes (|k| <= 448). Accumulating 128-dim halves in FP16 stays
            // strictly bounded by |sum| <= 448 * l1 / q_sc <= 58000 << 65504.
            q_sc = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
        }
        const float inv_qsc = 1.0f / q_sc;
        if (lane == 0) sqscale[row] = q_sc;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sq[row * kStride + lane + 32 * r] = E::from_float(values[r] * inv_qsc);
        }
    }
    if (thread == 0) {
        sstate[0] = 0;
        sstate[1] = 0;
        sstate[2] = 0;
        sstate[3] = -32;
        sstate[4] = -32;
    }
    __syncthreads();

    float o[8][4] = {};
    const int srow = thread >> 3;  // 0..15: all 4 warps active
    const int ssub = thread & 7;
    float m_run    = -INFINITY;
    float l_run    = 0.0f;
    float u_run    = 1.0f;
    const int dense_total = both_dense ? (max(p0, p1) + 1) : 0;

    for (int dense_base = 0;; dense_base += kChunkKeys) {
        __syncthreads();
        if (both_dense) {
            if (dense_base >= dense_total) break;
            if (thread < kChunkKeys) {
                const int pos = dense_base + thread;
                if (pos < dense_total) {
                    spos[thread]  = pos;
                    smask[thread] = (pos <= p0 ? 1 : 0) | ((has_t1 && pos <= p1) ? 2 : 0);
                } else {
                    spos[thread]  = -1;
                    smask[thread] = 0;
                }
            }
            __syncthreads();
        } else {
            {
                const int cur_b0 = sstate[0] >> 2;
                const int cur_b1 = sstate[1] >> 2;
                const bool need0 = !list0.dense && sstate[0] < list0.selected_keys && (cur_b0 - sstate[3] > 24);
                const bool need1 = has_t1 && !list1.dense && sstate[1] < list1.selected_keys && (cur_b1 - sstate[4] > 24);
                if (need0 && thread < 32) {
                    const int bi = cur_b0 + thread;
                    ssel0[thread] = (bi * qsa::kBlock < list0.selected_keys) ? sel0[bi] : INT_MAX;
                }
                if (need1 && thread >= 32 && thread < 64) {
                    const int lane1 = thread - 32;
                    const int bi = cur_b1 + lane1;
                    ssel1[lane1] = (bi * qsa::kBlock < list1.selected_keys) ? sel1[bi] : INT_MAX;
                }
                if (need0 || need1) {
                    __syncthreads();
                    if (thread == 0) {
                        if (need0) sstate[3] = cur_b0;
                        if (need1) sstate[4] = cur_b1;
                    }
                }
            }
            if (thread == 0) {
                int i0 = sstate[0];
                int i1 = sstate[1];
                const int base0 = sstate[3];
                const int base1 = sstate[4];
                auto pos0 = [&](int i) {
                    if (!list0.dense && i < list0.selected_keys) {
                        const int bi = i >> 2;
                        const int blk = (bi - base0 < 32) ? ssel0[bi - base0] : sel0[bi];
                        return blk * qsa::kBlock + (i & 3);
                    }
                    return list0.position(sel0, i);
                };
                auto pos1 = [&](int i) {
                    if (!list1.dense && i < list1.selected_keys) {
                        const int bi = i >> 2;
                        const int blk = (bi - base1 < 32) ? ssel1[bi - base1] : sel1[bi];
                        return blk * qsa::kBlock + (i & 3);
                    }
                    return list1.position(sel1, i);
                };
                int n  = 0;
                while (n + qsa::kBlock <= kChunkKeys &&
                       ((!list0.dense && i0 < list0.selected_keys) ||
                        (has_t1 && !list1.dense && i1 < list1.selected_keys))) {
                    const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                    const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                    const bool blk0 = !list0.dense && i0 < list0.selected_keys && ((i0 & 3) == 0);
                    const bool blk1 = has_t1 && !list1.dense && i1 < list1.selected_keys && ((i1 & 3) == 0);
                    if (k0 < k1 && blk0 && (k0 + 3 < k1)) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k0 + j; smask[n + j] = 1; }
                        i0 += 4; n += 4;
                    } else if (k1 < k0 && blk1 && (k1 + 3 < k0)) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k1 + j; smask[n + j] = 2; }
                        i1 += 4; n += 4;
                    } else if (k0 == k1 && blk0 && blk1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k0 + j; smask[n + j] = 3; }
                        i0 += 4; i1 += 4; n += 4;
                    } else {
                        const int km = k0 < k1 ? k0 : k1;
                        int mk = 0;
                        if (k0 == km) { mk |= 1; ++i0; }
                        if (k1 == km) { mk |= 2; ++i1; }
                        spos[n] = km; smask[n] = mk; ++n;
                    }
                }
                while (n < kChunkKeys) {
                    const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                    const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                    if (k0 == INT_MAX && k1 == INT_MAX) break;
                    const int km = k0 < k1 ? k0 : k1;
                    int mk = 0;
                    if (k0 == km) { mk |= 1; ++i0; }
                    if (k1 == km) { mk |= 2; ++i1; }
                    spos[n] = km; smask[n] = mk; ++n;
                }
                for (int j = n; j < kChunkKeys; ++j) { spos[j] = -1; smask[j] = 0; }
                sstate[0] = i0;
                sstate[1] = i1;
                sstate[2] = n;
            }
            __syncthreads();
            if (sstate[2] == 0) break;
        }
        int4 v_codes[kChunkKeys * (kD / 16) / kThreads];
        if constexpr (Format == QsaKvFormat::K8V8) {
            // Prefetch V scales into svscale alongside K so softmax can run in parallel with V unpack.
            fetch_k8v8_v_scales<KvHeads>(cache, kv_head, spos, block_table, svscale, thread);
            load_k8v8_half<true, KvHeads>(cache, kv_head, spos, block_table, sk, skscale, thread);
            // Issue V global loads ahead of QK^T so DRAM latency hides behind Tensor Core MMA.
            fetch_k8v8_v_codes<KvHeads>(cache, kv_head, spos, block_table, v_codes, thread);
        } else {
            load_chunk<Format, KvHeads>(cache, kv_head, spos, block_table, sk, sv, skscale, svscale,
                                        thread);
        }

        // S = Q K^T (full 16x8x16 MMA: rows 0..7 = t0, rows 8..15 = t1).
        // Two 128-dim FP16-accumulating halves (2x SM120 issue rate) folded into FP32; Holder L1
        // query scaling (`sqscale`) guarantees |half_sum| <= 58000 < 65504.
        {
            float acc[4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned d0 = 0u, d1 = 0u;
#pragma unroll
                for (int ksub = 0; ksub < kD / 32; ksub += 2) {
                    const int ks  = half * (kD / 32) + ksub;
                    const int key = warp * 8 + (lane & 7);
                    const int col = ks * 16 + (lane >> 3) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                    unsigned qa0[4], qa1[4];
                    const int qrow = lane & 15;
                    const int qsub = (lane >> 4) * 8;
                    ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                                smem_addr(sq + qrow * kStride + ks * 16 + qsub));
                    ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                                smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
                    if (ksub == 0) {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
                    } else {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1, d0, d1);
                    }
                    mma_f16_f16acc(d0, d1, qa1[0], qa1[1], qa1[2], qa1[3], b2, b3, d0, d1);
                }
                const float2 f0 = E::unpack(d0);
                const float2 f1 = E::unpack(d1);
                acc[0] += f0.x;
                acc[1] += f0.y;
                acc[2] += f1.x;
                acc[3] += f1.y;
            }
            const int key   = warp * 8 + 2 * c;
            const float sc0 = kScaleLog2 * skscale[key];
            const float sc1 = kScaleLog2 * skscale[key + 1];
            const float qs0 = sqscale[g];
            const float qs1 = sqscale[g + 8];
            const int m0    = smask[key];
            const int m1    = smask[key + 1];
            store_vec(ss + g * kSStride + key,
                      make_float2((m0 & 1) ? acc[0] * (sc0 * qs0) : -INFINITY,
                                  (m1 & 1) ? acc[1] * (sc1 * qs0) : -INFINITY));
            store_vec(ss + (g + 8) * kSStride + key,
                      make_float2((m0 & 2) ? acc[2] * (sc0 * qs1) : -INFINITY,
                                  (m1 & 2) ? acc[3] * (sc1 * qs1) : -INFINITY));
        }
        __syncthreads();

        // Unpack prefetched V into sv (aliases sk, now dead) — shares the softmax __syncthreads() below.
        if constexpr (Format == QsaKvFormat::K8V8) {
            unpack_k8v8_codes_n<kChunkKeys>(v_codes, sv, thread);
        }

        // Online softmax across all 16 rows (8 threads per row, all 4 warps active).
        {
            const float4 a    = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local     = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);
            const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = (s4[i] == -INFINITY) ? 0.0f : exp2_approx(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run = l_run * alpha + sum;
            m_run = m_new;
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;
                const float inv_u = 1.0f / u;
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
                alpha_out = alpha * (u_run * inv_u);
                u_run     = u;
            }
            store_vec(sp + srow * kPStride + ssub * 4,
                      make_uint2(E::pack(p[0], p[1]), E::pack(p[2], p[3])));
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        // O = alpha * O + P V. For K8V8, chunk sum is strictly bounded by |sum| <= 32 * 448 = 14336
        // << 65504, so FP16-accumulating MMA over the 2 k-steps cannot overflow before FP32 fold.
        {
            const float alpha0 = salpha[g];
            const float alpha1 = salpha[g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                o[nt][2] *= alpha1;
                o[nt][3] *= alpha1;
            }
            unsigned pa[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                ldmatrix_x4(pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], smem_addr(sp + offset));
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                const int k0  = (lane & 7) + (((lane >> 3) & 1) << 3);
                unsigned b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + k0 * kStride + dim));
                ldmatrix_x4_t(b4, b5, b6, b7, smem_addr(sv + (k0 + 16) * kStride + dim));
                if constexpr (Format == QsaKvFormat::K8V8) {
                    unsigned d0, d1, d2, d3;
                    mma_f16_f16acc(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                    mma_f16_f16acc(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b2, b3);
                    mma_f16_f16acc(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b4, b5, d0, d1);
                    mma_f16_f16acc(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b6, b7, d2, d3);
                    const float2 f0 = E::unpack(d0), f1 = E::unpack(d1);
                    const float2 f2 = E::unpack(d2), f3 = E::unpack(d3);
                    o[2 * np][0]     += f0.x; o[2 * np][1]     += f0.y;
                    o[2 * np][2]     += f1.x; o[2 * np][3]     += f1.y;
                    o[2 * np + 1][0] += f2.x; o[2 * np + 1][1] += f2.y;
                    o[2 * np + 1][2] += f3.x; o[2 * np + 1][3] += f3.y;
                } else {
                    E::mma(o[2 * np], pa[0], b0, b1);
                    E::mma(o[2 * np + 1], pa[0], b2, b3);
                    E::mma(o[2 * np], pa[1], b4, b5);
                    E::mma(o[2 * np + 1], pa[1], b6, b7);
                }
            }
        }
    }

    if (ssub == 0) sl[srow] = l_run;
    __syncthreads();
    float* so  = reinterpret_cast<float*>(sk);
    float inv0 = 1.0f / sl[g];
    float inv1 = has_t1 ? (1.0f / sl[g + 8]) : 0.0f;
    if constexpr (Format == QsaKvFormat::K8V8) {
        const float u_final = *su_cur;
        inv0                = u_final / sl[g];
        if (has_t1) inv1    = u_final / sl[g + 8];
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dim = warp * 64 + nt * 8 + 2 * c;
        store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
        if (has_t1) {
            store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
        }
    }
    __syncthreads();
    const int out_rows = has_t1 ? 16 : qsa::kGroup;
    for (int row = warp; row < out_rows; row += kWarps) {
        const int hrow = row & 7;
        if (hrow >= qsa::kGroup) continue;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
        store_output_row<Format, KvHeads>(values, (row >= 8) ? t1 : t0,
                                          kv_head * qsa::kGroup + hrow, qkv, out, lane);
    }
}

template <QsaKvFormat Format, int KvHeads>
__global__ __launch_bounds__(kThreads, Format == QsaKvFormat::K8V8 ? 3 : 2) void
    qsa_attention_pair_packed_kernel(KvPlanes cache, const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ qkv,
                                     const std::int32_t* __restrict__ positions,
                                     const std::int32_t* __restrict__ selected,
                                     const std::int32_t* __restrict__ counts,
                                     QsaPackedSeqTable table, __nv_bfloat16* __restrict__ out) {
    static_assert(kHalfGroup && Format != QsaKvFormat::BF16);
    using Geometry = qsa::TpGeometry<KvHeads>;
    using E        = Elem<Format>;
    using T        = typename E::type;
    const int seq  = static_cast<int>(blockIdx.z);
    if (seq >= table.num_seqs) return;
    const QsaPackedSeqDesc desc = table.seqs[seq];
    const int local_t0          = static_cast<int>(blockIdx.x) * 2;
    if (local_t0 >= desc.length) return;
    const bool has_t1                      = (local_t0 + 1) < desc.length;
    const int t0                           = desc.offset + local_t0;
    const int t1                           = t0 + 1;
    const std::int32_t* const block_table  = desc.block_table;

    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq          = reinterpret_cast<T*>(smem + PairSharedLayout::q);
    T* sk          = reinterpret_cast<T*>(smem + PairSharedLayout::k);
    T* sv          = reinterpret_cast<T*>(smem + (Format == QsaKvFormat::K8V8
                                                      ? PairSharedLayout::k
                                                      : PairSharedLayout::v_k8v4));
    constexpr int kExtra = Format == QsaKvFormat::K8V8 ? 0 : (kChunkKeys * kStride * 2);
    float* ss      = reinterpret_cast<float*>(smem + PairSharedLayout::s + kExtra);
    T* sp          = reinterpret_cast<T*>(smem + PairSharedLayout::p + kExtra);
    int* spos      = reinterpret_cast<int*>(smem + PairSharedLayout::pos + kExtra);
    int* smask     = reinterpret_cast<int*>(smem + PairSharedLayout::mask + kExtra);
    float* salpha  = reinterpret_cast<float*>(smem + PairSharedLayout::alpha + kExtra);
    float* sl      = reinterpret_cast<float*>(smem + PairSharedLayout::l + kExtra);
    float* skscale = reinterpret_cast<float*>(smem + PairSharedLayout::kscale + kExtra);
    float* svscale = reinterpret_cast<float*>(smem + PairSharedLayout::vscale + kExtra);
    float* su_cur  = reinterpret_cast<float*>(smem + PairSharedLayout::u_cur + kExtra);
    int* sstate    = reinterpret_cast<int*>(smem + PairSharedLayout::state + kExtra);
    int* ssel0     = reinterpret_cast<int*>(smem + PairSharedLayout::sel0 + kExtra);
    int* ssel1     = reinterpret_cast<int*>(smem + PairSharedLayout::sel1 + kExtra);
    float* sqscale = reinterpret_cast<float*>(smem + PairSharedLayout::qscale + kExtra);

    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const std::int32_t p0    = positions[t0];
    const std::int32_t p1    = has_t1 ? positions[t1] : -1;
    const KeyList list0      = make_key_list(p0, counts != nullptr ? counts[t0] : 0);
    const KeyList list1 =
        has_t1 ? make_key_list(p1, counts != nullptr ? counts[t1] : 0) : KeyList{0, 0, 0, true};
    const std::int32_t* sel0 =
        selected != nullptr ? (selected + static_cast<std::int64_t>(t0) * qsa::kTopBlocks)
                            : nullptr;
    const std::int32_t* sel1 =
        (has_t1 && selected != nullptr)
            ? (selected + static_cast<std::int64_t>(t1) * qsa::kTopBlocks)
            : nullptr;
    const bool both_dense = list0.dense && list1.dense;

    for (int row = warp; row < 16; row += kWarps) {
        const bool is_t1 = row >= 8;
        const int hrow   = row & 7;
        float values[8];
        if ((!is_t1 || has_t1) && hrow < qsa::kGroup) {
            const int tok = is_t1 ? t1 : t0;
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(tok) * Geometry::kHeads +
                     kv_head * qsa::kGroup + hrow) *
                        kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
        float q_sc = 1.0f;
        if constexpr (Format == QsaKvFormat::K8V8 || Format == QsaKvFormat::K8V4) {
            float l1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
            l1   = warp_sum(l1);
            q_sc = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
        }
        const float inv_qsc = 1.0f / q_sc;
        if (lane == 0) sqscale[row] = q_sc;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sq[row * kStride + lane + 32 * r] = E::from_float(values[r] * inv_qsc);
        }
    }
    if (thread == 0) {
        sstate[0] = 0;
        sstate[1] = 0;
        sstate[2] = 0;
        sstate[3] = -32;
        sstate[4] = -32;
    }
    __syncthreads();

    float o[8][4]         = {};
    const int srow        = thread >> 3;
    const int ssub        = thread & 7;
    float m_run           = -INFINITY;
    float l_run           = 0.0f;
    float u_run           = 1.0f;
    const int dense_total = both_dense ? (max(p0, p1) + 1) : 0;

    for (int dense_base = 0;; dense_base += kChunkKeys) {
        __syncthreads();
        if (both_dense) {
            if (dense_base >= dense_total) break;
            if (thread < kChunkKeys) {
                const int pos = dense_base + thread;
                if (pos < dense_total) {
                    spos[thread]  = pos;
                    smask[thread] = (pos <= p0 ? 1 : 0) | ((has_t1 && pos <= p1) ? 2 : 0);
                } else {
                    spos[thread]  = -1;
                    smask[thread] = 0;
                }
            }
            __syncthreads();
        } else {
            {
                const int cur_b0 = sstate[0] >> 2;
                const int cur_b1 = sstate[1] >> 2;
                const bool need0 = !list0.dense && sstate[0] < list0.selected_keys &&
                                   (cur_b0 - sstate[3] > 24);
                const bool need1 = has_t1 && !list1.dense && sstate[1] < list1.selected_keys &&
                                   (cur_b1 - sstate[4] > 24);
                if (need0 && thread < 32) {
                    const int bi  = cur_b0 + thread;
                    ssel0[thread] = (bi * qsa::kBlock < list0.selected_keys) ? sel0[bi] : INT_MAX;
                }
                if (need1 && thread >= 32 && thread < 64) {
                    const int lane1 = thread - 32;
                    const int bi    = cur_b1 + lane1;
                    ssel1[lane1]    = (bi * qsa::kBlock < list1.selected_keys) ? sel1[bi] : INT_MAX;
                }
                if (need0 || need1) {
                    __syncthreads();
                    if (thread == 0) {
                        if (need0) sstate[3] = cur_b0;
                        if (need1) sstate[4] = cur_b1;
                    }
                }
            }
            if (thread == 0) {
                int i0          = sstate[0];
                int i1          = sstate[1];
                const int base0 = sstate[3];
                const int base1 = sstate[4];
                auto pos0       = [&](int i) {
                    if (!list0.dense && i < list0.selected_keys) {
                        const int bi  = i >> 2;
                        const int blk = (bi - base0 < 32) ? ssel0[bi - base0] : sel0[bi];
                        return blk * qsa::kBlock + (i & 3);
                    }
                    return list0.position(sel0, i);
                };
                auto pos1 = [&](int i) {
                    if (!list1.dense && i < list1.selected_keys) {
                        const int bi  = i >> 2;
                        const int blk = (bi - base1 < 32) ? ssel1[bi - base1] : sel1[bi];
                        return blk * qsa::kBlock + (i & 3);
                    }
                    return list1.position(sel1, i);
                };
                int n = 0;
                while (n + qsa::kBlock <= kChunkKeys &&
                       ((!list0.dense && i0 < list0.selected_keys) ||
                        (has_t1 && !list1.dense && i1 < list1.selected_keys))) {
                    const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                    const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                    const bool blk0 =
                        !list0.dense && i0 < list0.selected_keys && ((i0 & 3) == 0);
                    const bool blk1 =
                        has_t1 && !list1.dense && i1 < list1.selected_keys && ((i1 & 3) == 0);
                    if (k0 < k1 && blk0 && (k0 + 3 < k1)) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k0 + j; smask[n + j] = 1; }
                        i0 += 4;
                        n += 4;
                    } else if (k1 < k0 && blk1 && (k1 + 3 < k0)) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k1 + j; smask[n + j] = 2; }
                        i1 += 4;
                        n += 4;
                    } else if (k0 == k1 && blk0 && blk1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k0 + j; smask[n + j] = 3; }
                        i0 += 4;
                        i1 += 4;
                        n += 4;
                    } else {
                        const int km = k0 < k1 ? k0 : k1;
                        int mk       = 0;
                        if (k0 == km) { mk |= 1; ++i0; }
                        if (k1 == km) { mk |= 2; ++i1; }
                        spos[n]  = km;
                        smask[n] = mk;
                        ++n;
                    }
                }
                while (n < kChunkKeys) {
                    const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                    const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                    if (k0 == INT_MAX && k1 == INT_MAX) break;
                    const int km = k0 < k1 ? k0 : k1;
                    int mk       = 0;
                    if (k0 == km) { mk |= 1; ++i0; }
                    if (k1 == km) { mk |= 2; ++i1; }
                    spos[n]  = km;
                    smask[n] = mk;
                    ++n;
                }
                for (int j = n; j < kChunkKeys; ++j) { spos[j] = -1; smask[j] = 0; }
                sstate[0] = i0;
                sstate[1] = i1;
                sstate[2] = n;
            }
            __syncthreads();
            if (sstate[2] == 0) break;
        }
        int4 v_codes[kChunkKeys * (kD / 16) / kThreads];
        if constexpr (Format == QsaKvFormat::K8V8) {
            fetch_k8v8_v_scales<KvHeads>(cache, kv_head, spos, block_table, svscale, thread);
            load_k8v8_half<true, KvHeads>(cache, kv_head, spos, block_table, sk, skscale, thread);
            fetch_k8v8_v_codes<KvHeads>(cache, kv_head, spos, block_table, v_codes, thread);
        } else {
            load_chunk<Format, KvHeads>(cache, kv_head, spos, block_table, sk, sv, skscale, svscale,
                                        thread);
        }

        {
            float acc[4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned d0 = 0u, d1 = 0u;
#pragma unroll
                for (int ksub = 0; ksub < kD / 32; ksub += 2) {
                    const int ks  = half * (kD / 32) + ksub;
                    const int key = warp * 8 + (lane & 7);
                    const int col = ks * 16 + (lane >> 3) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                    unsigned qa0[4], qa1[4];
                    const int qrow = lane & 15;
                    const int qsub = (lane >> 4) * 8;
                    ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                                smem_addr(sq + qrow * kStride + ks * 16 + qsub));
                    ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                                smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
                    if (ksub == 0) {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
                    } else {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1, d0, d1);
                    }
                    mma_f16_f16acc(d0, d1, qa1[0], qa1[1], qa1[2], qa1[3], b2, b3, d0, d1);
                }
                const float2 f0 = E::unpack(d0);
                const float2 f1 = E::unpack(d1);
                acc[0] += f0.x;
                acc[1] += f0.y;
                acc[2] += f1.x;
                acc[3] += f1.y;
            }
            const int key   = warp * 8 + 2 * c;
            const float sc0 = kScaleLog2 * skscale[key];
            const float sc1 = kScaleLog2 * skscale[key + 1];
            const float qs0 = sqscale[g];
            const float qs1 = sqscale[g + 8];
            const int m0    = smask[key];
            const int m1    = smask[key + 1];
            store_vec(ss + g * kSStride + key,
                      make_float2((m0 & 1) ? acc[0] * (sc0 * qs0) : -INFINITY,
                                  (m1 & 1) ? acc[1] * (sc1 * qs0) : -INFINITY));
            store_vec(ss + (g + 8) * kSStride + key,
                      make_float2((m0 & 2) ? acc[2] * (sc0 * qs1) : -INFINITY,
                                  (m1 & 2) ? acc[3] * (sc1 * qs1) : -INFINITY));
        }
        __syncthreads();

        if constexpr (Format == QsaKvFormat::K8V8) {
            unpack_k8v8_codes_n<kChunkKeys>(v_codes, sv, thread);
        }

        {
            const float4 a    = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local     = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);
            const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = (s4[i] == -INFINITY) ? 0.0f : exp2_approx(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run           = l_run * alpha + sum;
            m_run           = m_new;
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;
                const float inv_u = 1.0f / u;
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
                alpha_out = alpha * (u_run * inv_u);
                u_run     = u;
            }
            store_vec(sp + srow * kPStride + ssub * 4,
                      make_uint2(E::pack(p[0], p[1]), E::pack(p[2], p[3])));
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        {
            const float alpha0 = salpha[g];
            const float alpha1 = salpha[g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                o[nt][2] *= alpha1;
                o[nt][3] *= alpha1;
            }
            unsigned pa[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                ldmatrix_x4(pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], smem_addr(sp + offset));
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                const int k0  = (lane & 7) + (((lane >> 3) & 1) << 3);
                unsigned b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + k0 * kStride + dim));
                ldmatrix_x4_t(b4, b5, b6, b7, smem_addr(sv + (k0 + 16) * kStride + dim));
                if constexpr (Format == QsaKvFormat::K8V8) {
                    unsigned d0, d1, d2, d3;
                    mma_f16_f16acc(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                    mma_f16_f16acc(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b2, b3);
                    mma_f16_f16acc(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b4, b5, d0, d1);
                    mma_f16_f16acc(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b6, b7, d2, d3);
                    const float2 f0 = E::unpack(d0), f1 = E::unpack(d1);
                    const float2 f2 = E::unpack(d2), f3 = E::unpack(d3);
                    o[2 * np][0] += f0.x;
                    o[2 * np][1] += f0.y;
                    o[2 * np][2] += f1.x;
                    o[2 * np][3] += f1.y;
                    o[2 * np + 1][0] += f2.x;
                    o[2 * np + 1][1] += f2.y;
                    o[2 * np + 1][2] += f3.x;
                    o[2 * np + 1][3] += f3.y;
                } else {
                    E::mma(o[2 * np], pa[0], b0, b1);
                    E::mma(o[2 * np + 1], pa[0], b2, b3);
                    E::mma(o[2 * np], pa[1], b4, b5);
                    E::mma(o[2 * np + 1], pa[1], b6, b7);
                }
            }
        }
    }

    if (ssub == 0) sl[srow] = l_run;
    __syncthreads();
    float* so  = reinterpret_cast<float*>(sk);
    float inv0 = 1.0f / sl[g];
    float inv1 = has_t1 ? (1.0f / sl[g + 8]) : 0.0f;
    if constexpr (Format == QsaKvFormat::K8V8) {
        const float u_final = *su_cur;
        inv0                = u_final / sl[g];
        if (has_t1) inv1    = u_final / sl[g + 8];
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dim = warp * 64 + nt * 8 + 2 * c;
        store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
        if (has_t1) {
            store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
        }
    }
    __syncthreads();
    const int out_rows = has_t1 ? 16 : qsa::kGroup;
    for (int row = warp; row < out_rows; row += kWarps) {
        const int hrow = row & 7;
        if (hrow >= qsa::kGroup) continue;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
        store_output_row<Format, KvHeads>(values, (row >= 8) ? t1 : t0,
                                          kv_head * qsa::kGroup + hrow, qkv, out, lane);
    }
}

// Decode/verify-only 2-query sorted-union batched attention kernel (K8V8/K8V4, kHalfGroup):
// pairs adjacent verify tokens (t0, t1) of each active sequence into rows 0..7 and 8..15 of each
// m16n8k16 MMA tile so shared KV blocks are read and dequantized once across both tokens.
// Handles padded batch slots (positions < 0) by writing zeros, matching qsa_attention_kernel.
template <QsaKvFormat Format, int KvHeads>
__global__ __launch_bounds__(kThreads, Format == QsaKvFormat::K8V8 ? 3 : 2) void qsa_attention_pair_batched_kernel(
    KvPlanes cache, const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qkv,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ selected,
    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ block_tables,
    std::int32_t max_pages_per_seq, std::int32_t tokens_per_seq, __nv_bfloat16* __restrict__ out) {
    static_assert(kHalfGroup && Format != QsaKvFormat::BF16);
    using Geometry = qsa::TpGeometry<KvHeads>;
    using E        = Elem<Format>;
    using T        = typename E::type;
    pdl_trigger();
    pdl_wait();
    q         = pdl_coherent(q);
    qkv       = pdl_coherent(qkv);
    positions = pdl_coherent(positions);
    selected  = pdl_coherent(selected);
    counts    = pdl_coherent(counts);
    block_tables = pdl_coherent(block_tables);

    const int seq      = static_cast<int>(blockIdx.z);
    const int local_t0 = static_cast<int>(blockIdx.x) * 2;
    if (local_t0 >= tokens_per_seq) return;
    const int thread  = static_cast<int>(threadIdx.x);
    const int warp    = thread >> 5;
    const int lane    = thread & 31;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int g       = lane >> 2;
    const int c       = lane & 3;

    const int t0          = seq * tokens_per_seq + local_t0;
    const int t1          = t0 + 1;
    const bool has_t1_raw = (local_t0 + 1) < tokens_per_seq;
    const std::int32_t p0 = positions[t0];
    const std::int32_t p1 = has_t1_raw ? positions[t1] : -1;
    if (p0 < 0) {
        for (int row = warp; row < qsa::kGroup; row += kWarps) {
            __nv_bfloat16* dst0 =
                out + static_cast<std::int64_t>(t0) * Geometry::kOutLd + (kv_head * qsa::kGroup + row) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) dst0[lane + 32 * r] = __float2bfloat16_rn(0.0f);
            if (has_t1_raw && p1 < 0) {
                __nv_bfloat16* dst1 = out + static_cast<std::int64_t>(t1) * Geometry::kOutLd +
                                      (kv_head * qsa::kGroup + row) * kD;
#pragma unroll
                for (int r = 0; r < 8; ++r) dst1[lane + 32 * r] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }
    const bool has_t1 = has_t1_raw && (p1 >= 0);
    if (has_t1_raw && !has_t1) {
        for (int row = warp; row < qsa::kGroup; row += kWarps) {
            __nv_bfloat16* dst1 =
                out + static_cast<std::int64_t>(t1) * Geometry::kOutLd + (kv_head * qsa::kGroup + row) * kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) dst1[lane + 32 * r] = __float2bfloat16_rn(0.0f);
        }
    }

    const std::int32_t* const block_table =
        (block_tables != nullptr && max_pages_per_seq > 0)
            ? (block_tables + static_cast<std::int64_t>(seq) * max_pages_per_seq)
            : block_tables;

    extern __shared__ __align__(16) std::uint8_t smem[];
    T* sq          = reinterpret_cast<T*>(smem + PairSharedLayout::q);
    T* sk          = reinterpret_cast<T*>(smem + PairSharedLayout::k);
    T* sv          = reinterpret_cast<T*>(smem + (Format == QsaKvFormat::K8V8
                                                      ? PairSharedLayout::k
                                                      : PairSharedLayout::v_k8v4));
    constexpr int kExtra = Format == QsaKvFormat::K8V8 ? 0 : (kChunkKeys * kStride * 2);
    float* ss      = reinterpret_cast<float*>(smem + PairSharedLayout::s + kExtra);
    T* sp          = reinterpret_cast<T*>(smem + PairSharedLayout::p + kExtra);
    int* spos      = reinterpret_cast<int*>(smem + PairSharedLayout::pos + kExtra);
    int* smask     = reinterpret_cast<int*>(smem + PairSharedLayout::mask + kExtra);
    float* salpha  = reinterpret_cast<float*>(smem + PairSharedLayout::alpha + kExtra);
    float* sl      = reinterpret_cast<float*>(smem + PairSharedLayout::l + kExtra);
    float* skscale = reinterpret_cast<float*>(smem + PairSharedLayout::kscale + kExtra);
    float* svscale = reinterpret_cast<float*>(smem + PairSharedLayout::vscale + kExtra);
    float* su_cur  = reinterpret_cast<float*>(smem + PairSharedLayout::u_cur + kExtra);
    int* sstate    = reinterpret_cast<int*>(smem + PairSharedLayout::state + kExtra);
    int* ssel0     = reinterpret_cast<int*>(smem + PairSharedLayout::sel0 + kExtra);
    int* ssel1     = reinterpret_cast<int*>(smem + PairSharedLayout::sel1 + kExtra);
    float* sqscale = reinterpret_cast<float*>(smem + PairSharedLayout::qscale + kExtra);

    const KeyList list0 = make_key_list(p0, counts != nullptr ? counts[t0] : 0);
    const KeyList list1 =
        has_t1 ? make_key_list(p1, counts != nullptr ? counts[t1] : 0) : KeyList{0, 0, 0, true};
    const std::int32_t* sel0 =
        selected != nullptr ? (selected + static_cast<std::int64_t>(t0) * qsa::kTopBlocks)
                            : nullptr;
    const std::int32_t* sel1 =
        (has_t1 && selected != nullptr)
            ? (selected + static_cast<std::int64_t>(t1) * qsa::kTopBlocks)
            : nullptr;
    const bool both_dense = list0.dense && list1.dense;

    for (int row = warp; row < 16; row += kWarps) {
        const bool is_t1 = row >= 8;
        const int hrow   = row & 7;
        float values[8];
        if ((!is_t1 || has_t1) && hrow < qsa::kGroup) {
            const int tok = is_t1 ? t1 : t0;
            const __nv_bfloat16* src =
                q + (static_cast<std::int64_t>(tok) * Geometry::kHeads +
                     kv_head * qsa::kGroup + hrow) *
                        kD;
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = __bfloat162float(src[lane + 32 * r]);
            normalized_hadamard_d256_inplace(values, lane);
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) values[r] = 0.0f;
        }
        float q_sc = 1.0f;
        if constexpr (Format == QsaKvFormat::K8V8 || Format == QsaKvFormat::K8V4) {
            float l1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) l1 += fabsf(values[r]);
            l1   = warp_sum(l1);
            q_sc = fmaxf(1.0f, l1 * (448.0f / 58000.0f));
        }
        const float inv_qsc = 1.0f / q_sc;
        if (lane == 0) sqscale[row] = q_sc;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sq[row * kStride + lane + 32 * r] = E::from_float(values[r] * inv_qsc);
        }
    }
    if (thread == 0) {
        sstate[0] = 0;
        sstate[1] = 0;
        sstate[2] = 0;
        sstate[3] = -32;
        sstate[4] = -32;
    }
    __syncthreads();

    float o[8][4]         = {};
    const int srow        = thread >> 3;
    const int ssub        = thread & 7;
    float m_run           = -INFINITY;
    float l_run           = 0.0f;
    float u_run           = 1.0f;
    const int dense_total = both_dense ? (max(p0, p1) + 1) : 0;

    for (int dense_base = 0;; dense_base += kChunkKeys) {
        __syncthreads();
        if (both_dense) {
            if (dense_base >= dense_total) break;
            if (thread < kChunkKeys) {
                const int pos = dense_base + thread;
                if (pos < dense_total) {
                    spos[thread]  = pos;
                    smask[thread] = (pos <= p0 ? 1 : 0) | ((has_t1 && pos <= p1) ? 2 : 0);
                } else {
                    spos[thread]  = -1;
                    smask[thread] = 0;
                }
            }
            __syncthreads();
        } else {
            {
                const int cur_b0 = sstate[0] >> 2;
                const int cur_b1 = sstate[1] >> 2;
                const bool need0 = !list0.dense && sstate[0] < list0.selected_keys &&
                                   (cur_b0 - sstate[3] > 24);
                const bool need1 = has_t1 && !list1.dense && sstate[1] < list1.selected_keys &&
                                   (cur_b1 - sstate[4] > 24);
                if (need0 && thread < 32) {
                    const int bi  = cur_b0 + thread;
                    ssel0[thread] = (bi * qsa::kBlock < list0.selected_keys) ? sel0[bi] : INT_MAX;
                }
                if (need1 && thread >= 32 && thread < 64) {
                    const int lane1 = thread - 32;
                    const int bi    = cur_b1 + lane1;
                    ssel1[lane1]    = (bi * qsa::kBlock < list1.selected_keys) ? sel1[bi] : INT_MAX;
                }
                if (need0 || need1) {
                    __syncthreads();
                    if (thread == 0) {
                        if (need0) sstate[3] = cur_b0;
                        if (need1) sstate[4] = cur_b1;
                    }
                }
            }
            if (thread == 0) {
                int i0          = sstate[0];
                int i1          = sstate[1];
                const int base0 = sstate[3];
                const int base1 = sstate[4];
                auto pos0       = [&](int i) {
                    if (!list0.dense && i < list0.selected_keys) {
                        const int bi  = i >> 2;
                        const int blk = (bi - base0 < 32) ? ssel0[bi - base0] : sel0[bi];
                        return blk * qsa::kBlock + (i & 3);
                    }
                    return list0.position(sel0, i);
                };
                auto pos1 = [&](int i) {
                    if (!list1.dense && i < list1.selected_keys) {
                        const int bi  = i >> 2;
                        const int blk = (bi - base1 < 32) ? ssel1[bi - base1] : sel1[bi];
                        return blk * qsa::kBlock + (i & 3);
                    }
                    return list1.position(sel1, i);
                };
                int n = 0;
                while (n + qsa::kBlock <= kChunkKeys &&
                       ((!list0.dense && i0 < list0.selected_keys) ||
                        (has_t1 && !list1.dense && i1 < list1.selected_keys))) {
                    const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                    const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                    const bool blk0 =
                        !list0.dense && i0 < list0.selected_keys && ((i0 & 3) == 0);
                    const bool blk1 =
                        has_t1 && !list1.dense && i1 < list1.selected_keys && ((i1 & 3) == 0);
                    if (k0 < k1 && blk0 && (k0 + 3 < k1)) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k0 + j; smask[n + j] = 1; }
                        i0 += 4;
                        n += 4;
                    } else if (k1 < k0 && blk1 && (k1 + 3 < k0)) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k1 + j; smask[n + j] = 2; }
                        i1 += 4;
                        n += 4;
                    } else if (k0 == k1 && blk0 && blk1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { spos[n + j] = k0 + j; smask[n + j] = 3; }
                        i0 += 4;
                        i1 += 4;
                        n += 4;
                    } else {
                        const int km = k0 < k1 ? k0 : k1;
                        int mk       = 0;
                        if (k0 == km) { mk |= 1; ++i0; }
                        if (k1 == km) { mk |= 2; ++i1; }
                        spos[n]  = km;
                        smask[n] = mk;
                        ++n;
                    }
                }
                while (n < kChunkKeys) {
                    const int k0 = i0 < list0.keys ? pos0(i0) : INT_MAX;
                    const int k1 = (has_t1 && i1 < list1.keys) ? pos1(i1) : INT_MAX;
                    if (k0 == INT_MAX && k1 == INT_MAX) break;
                    const int km = k0 < k1 ? k0 : k1;
                    int mk       = 0;
                    if (k0 == km) { mk |= 1; ++i0; }
                    if (k1 == km) { mk |= 2; ++i1; }
                    spos[n]  = km;
                    smask[n] = mk;
                    ++n;
                }
                for (int j = n; j < kChunkKeys; ++j) { spos[j] = -1; smask[j] = 0; }
                sstate[0] = i0;
                sstate[1] = i1;
                sstate[2] = n;
            }
            __syncthreads();
            if (sstate[2] == 0) break;
        }
        int4 v_codes[kChunkKeys * (kD / 16) / kThreads];
        if constexpr (Format == QsaKvFormat::K8V8) {
            fetch_k8v8_v_scales<KvHeads>(cache, kv_head, spos, block_table, svscale, thread);
            load_k8v8_half<true, KvHeads>(cache, kv_head, spos, block_table, sk, skscale, thread);
            fetch_k8v8_v_codes<KvHeads>(cache, kv_head, spos, block_table, v_codes, thread);
        } else {
            load_chunk<Format, KvHeads>(cache, kv_head, spos, block_table, sk, sv, skscale, svscale,
                                        thread);
        }

        {
            float acc[4] = {};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned d0 = 0u, d1 = 0u;
#pragma unroll
                for (int ksub = 0; ksub < kD / 32; ksub += 2) {
                    const int ks  = half * (kD / 32) + ksub;
                    const int key = warp * 8 + (lane & 7);
                    const int col = ks * 16 + (lane >> 3) * 8;
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, smem_addr(sk + key * kStride + col));
                    unsigned qa0[4], qa1[4];
                    const int qrow = lane & 15;
                    const int qsub = (lane >> 4) * 8;
                    ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3],
                                smem_addr(sq + qrow * kStride + ks * 16 + qsub));
                    ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3],
                                smem_addr(sq + qrow * kStride + (ks + 1) * 16 + qsub));
                    if (ksub == 0) {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1);
                    } else {
                        mma_f16_f16acc(d0, d1, qa0[0], qa0[1], qa0[2], qa0[3], b0, b1, d0, d1);
                    }
                    mma_f16_f16acc(d0, d1, qa1[0], qa1[1], qa1[2], qa1[3], b2, b3, d0, d1);
                }
                const float2 f0 = E::unpack(d0);
                const float2 f1 = E::unpack(d1);
                acc[0] += f0.x;
                acc[1] += f0.y;
                acc[2] += f1.x;
                acc[3] += f1.y;
            }
            const int key   = warp * 8 + 2 * c;
            const float sc0 = kScaleLog2 * skscale[key];
            const float sc1 = kScaleLog2 * skscale[key + 1];
            const float qs0 = sqscale[g];
            const float qs1 = sqscale[g + 8];
            const int m0    = smask[key];
            const int m1    = smask[key + 1];
            store_vec(ss + g * kSStride + key,
                      make_float2((m0 & 1) ? acc[0] * (sc0 * qs0) : -INFINITY,
                                  (m1 & 1) ? acc[1] * (sc1 * qs0) : -INFINITY));
            store_vec(ss + (g + 8) * kSStride + key,
                      make_float2((m0 & 2) ? acc[2] * (sc0 * qs1) : -INFINITY,
                                  (m1 & 2) ? acc[3] * (sc1 * qs1) : -INFINITY));
        }
        __syncthreads();

        if constexpr (Format == QsaKvFormat::K8V8) {
            unpack_k8v8_codes_n<kChunkKeys>(v_codes, sv, thread);
        }

        {
            const float4 a    = load_vec<float4>(ss + srow * kSStride + ssub * 4);
            const float s4[4] = {a.x, a.y, a.z, a.w};
            float m_local     = fmaxf(fmaxf(s4[0], s4[1]), fmaxf(s4[2], s4[3]));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 1));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 2));
            m_local           = fmaxf(m_local, __shfl_xor_sync(kFullWarpMask, m_local, 4));
            const float m_new = fmaxf(m_run, m_local);
            const float alpha = (m_new == -INFINITY) ? 1.0f : exp2_approx(m_run - m_new);
            float p[4];
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = (s4[i] == -INFINITY) ? 0.0f : exp2_approx(s4[i] - m_new);
                sum += p[i];
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 4);
            l_run           = l_run * alpha + sum;
            m_run           = m_new;
            float alpha_out = alpha;
            if constexpr (Format == QsaKvFormat::K8V8) {
                float u = warp_max(svscale[lane]);
                if (u == 0.0f) u = u_run;
                const float inv_u = 1.0f / u;
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] *= svscale[ssub * 4 + i] * inv_u;
                alpha_out = alpha * (u_run * inv_u);
                u_run     = u;
            }
            store_vec(sp + srow * kPStride + ssub * 4,
                      make_uint2(E::pack(p[0], p[1]), E::pack(p[2], p[3])));
            if (ssub == 0) salpha[srow] = alpha_out;
            if (thread == 0) *su_cur = u_run;
        }
        __syncthreads();

        {
            const float alpha0 = salpha[g];
            const float alpha1 = salpha[g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                o[nt][2] *= alpha1;
                o[nt][3] *= alpha1;
            }
            unsigned pa[2][4];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int offset = (lane & 15) * kPStride + kk * 16 + (lane >> 4) * 8;
                ldmatrix_x4(pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], smem_addr(sp + offset));
            }
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int dim = warp * 64 + np * 16 + ((lane >> 4) << 3);
                const int k0  = (lane & 7) + (((lane >> 3) & 1) << 3);
                unsigned b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + k0 * kStride + dim));
                ldmatrix_x4_t(b4, b5, b6, b7, smem_addr(sv + (k0 + 16) * kStride + dim));
                if constexpr (Format == QsaKvFormat::K8V8) {
                    unsigned d0, d1, d2, d3;
                    mma_f16_f16acc(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                    mma_f16_f16acc(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3], b2, b3);
                    mma_f16_f16acc(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b4, b5, d0, d1);
                    mma_f16_f16acc(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3], b6, b7, d2, d3);
                    const float2 f0 = E::unpack(d0), f1 = E::unpack(d1);
                    const float2 f2 = E::unpack(d2), f3 = E::unpack(d3);
                    o[2 * np][0] += f0.x;
                    o[2 * np][1] += f0.y;
                    o[2 * np][2] += f1.x;
                    o[2 * np][3] += f1.y;
                    o[2 * np + 1][0] += f2.x;
                    o[2 * np + 1][1] += f2.y;
                    o[2 * np + 1][2] += f3.x;
                    o[2 * np + 1][3] += f3.y;
                } else {
                    E::mma(o[2 * np], pa[0], b0, b1);
                    E::mma(o[2 * np + 1], pa[0], b2, b3);
                    E::mma(o[2 * np], pa[1], b4, b5);
                    E::mma(o[2 * np + 1], pa[1], b6, b7);
                }
            }
        }
    }

    if (ssub == 0) sl[srow] = l_run;
    __syncthreads();
    float* so  = reinterpret_cast<float*>(sk);
    float inv0 = 1.0f / sl[g];
    float inv1 = has_t1 ? (1.0f / sl[g + 8]) : 0.0f;
    if constexpr (Format == QsaKvFormat::K8V8) {
        const float u_final = *su_cur;
        inv0                = u_final / sl[g];
        if (has_t1) inv1    = u_final / sl[g + 8];
    }
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int dim = warp * 64 + nt * 8 + 2 * c;
        store_vec(so + g * kOStride + dim, make_float2(o[nt][0] * inv0, o[nt][1] * inv0));
        if (has_t1) {
            store_vec(so + (g + 8) * kOStride + dim, make_float2(o[nt][2] * inv1, o[nt][3] * inv1));
        }
    }
    __syncthreads();
    const int out_rows = has_t1 ? 16 : qsa::kGroup;
    for (int row = warp; row < out_rows; row += kWarps) {
        const int hrow = row & 7;
        if (hrow >= qsa::kGroup) continue;
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = so[row * kOStride + lane + 32 * r];
        store_output_row<Format, KvHeads>(values, (row >= 8) ? t1 : t0,
                                          kv_head * qsa::kGroup + hrow, qkv, out, lane);
    }
}

// Split-K merge: one CTA per (token, query head); thread d owns output dim d. Every split's
// partial (empty splits wrote zeros) is loaded up front, independent of the split weights that
// warp 0 forms meanwhile, so the kernel pays about two global-load latencies.
constexpr int kMergeThreads = kD;
template <QsaKvFormat Format, int KvHeads>
__global__ __launch_bounds__(kMergeThreads) void qsa_attention_merge_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, std::int32_t splits,
    const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    static_assert(kMaxSplits <= 64, "warp 0 reads two split states per lane");
    __shared__ float weight[kMaxSplits];
    __shared__ float row_values[kD];
    __shared__ float sig_gate[kD];
    __shared__ float inv_total;
    __shared__ int active_end;
    pdl_trigger();
    pdl_wait();
    part_o  = pdl_coherent(part_o);
    part_ml = pdl_coherent(part_ml);
    qkv     = pdl_coherent(qkv);
    const int thread  = static_cast<int>(threadIdx.x);
    const int lane    = thread & 31;
    const int token   = static_cast<int>(blockIdx.x) / Geometry::kHeads;
    const int head    = static_cast<int>(blockIdx.x) % Geometry::kHeads;
    const int kv_head = head / qsa::kGroup;
    const int row     = head % qsa::kGroup;
    const std::int64_t base =
        (static_cast<std::int64_t>(token) * Geometry::kKvHeads + kv_head) * splits;
    const float* src = part_o + (base * qsa::kGroup + row) * kD + thread;
    // All 256 threads evaluate sigmoid(gate[d]) in parallel while warp 0 reduces part_ml,
    // replacing 8 serial sigmoids in warp 0 at the end of the kernel (bit-identical).
    const __nv_bfloat16* gate =
        qkv + static_cast<std::int64_t>(token) * Geometry::kQkvLd + head * 2 * kD + kD;
    sig_gate[thread] = sigmoid(__bfloat162float(gate[thread]));
    // Read part_ml first so we skip empty splits (avoids loading unwritten/zero part_o tiles).
    if (thread < 32) {
        float2 ml[2];
        int last_active = -1;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s = lane + 32 * k;
            ml[k] = s < splits ? load_vec<float2>(part_ml + ((base + s) * qsa::kGroup + row) * 2)
                               : make_float2(-INFINITY, 0.0f);
            if (ml[k].y > 0.0f) last_active = s;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            last_active = max(last_active, __shfl_xor_sync(kFullWarpMask, last_active, o));
        }
        float m_max = -INFINITY;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (ml[k].y > 0.0f) m_max = fmaxf(m_max, ml[k].x);
        }
        m_max       = warp_max(m_max);
        float total = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int s   = lane + 32 * k;
            const float w = ml[k].y > 0.0f ? exp2f(ml[k].x - m_max) : 0.0f;
            if (s < kMaxSplits) weight[s] = w;
            total += w * ml[k].y;
        }
        total = warp_sum(total);
        if (lane == 0) {
            inv_total  = total > 0.0f ? (1.0f / total) : 0.0f;
            active_end = last_active + 1;
        }
    }
    __syncthreads();
    const int n_active = active_end;
    constexpr std::int64_t kSplitStride = static_cast<std::int64_t>(qsa::kGroup) * kD;
    float acc = 0.0f;
    int s     = 0;
    for (; s + 4 <= n_active; s += 4) {
        const float p0 = src[s * kSplitStride];
        const float p1 = src[(s + 1) * kSplitStride];
        const float p2 = src[(s + 2) * kSplitStride];
        const float p3 = src[(s + 3) * kSplitStride];
        acc += weight[s] * p0;
        acc += weight[s + 1] * p1;
        acc += weight[s + 2] * p2;
        acc += weight[s + 3] * p3;
    }
    for (; s < n_active; ++s) {
        acc += weight[s] * src[s * kSplitStride];
    }
    row_values[thread] = acc * inv_total;
    __syncthreads();
    if (thread < 32) {
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) values[r] = row_values[lane + 32 * r];
        if constexpr (kRotated<Format>) normalized_hadamard_d256_inplace(values, lane);
        __nv_bfloat16* dst = out + static_cast<std::int64_t>(token) * Geometry::kOutLd + head * kD;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            dst[d]      = __float2bfloat16_rn(values[r] * sig_gate[d]);
        }
    }
}

std::once_flag g_attention_attributes_once;

void init_attention_attributes() {
    std::call_once(g_attention_attributes_once, [] {
        const void* kernels[] = {
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 2, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 2, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 2, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 2, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 2, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 2, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 1, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 1, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 1, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 1, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 1, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 1, false>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 2, true, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 2, false, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 2, true, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 2, false, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 2, true, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 2, false, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 1, true, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V4, 1, false, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 1, true, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::K8V8, 1, false, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 1, true, true>),
            reinterpret_cast<const void*>(qsa_attention_kernel<QsaKvFormat::BF16, 1, false, true>),
        };
        if constexpr (kHalfGroup) {
            if constexpr (PairSharedLayout::bytes > 48 * 1024) {
                CUDA_CHECK(cudaFuncSetAttribute(qsa_attention_pair_kernel<QsaKvFormat::K8V4, 2>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                PairSharedLayout::bytes));
                CUDA_CHECK(cudaFuncSetAttribute(qsa_attention_pair_kernel<QsaKvFormat::K8V4, 1>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                PairSharedLayout::bytes));
                CUDA_CHECK(cudaFuncSetAttribute(
                    qsa_attention_pair_packed_kernel<QsaKvFormat::K8V4, 2>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, PairSharedLayout::bytes));
                CUDA_CHECK(cudaFuncSetAttribute(
                    qsa_attention_pair_packed_kernel<QsaKvFormat::K8V4, 1>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, PairSharedLayout::bytes));
                CUDA_CHECK(cudaFuncSetAttribute(
                    qsa_attention_pair_batched_kernel<QsaKvFormat::K8V4, 2>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, PairSharedLayout::bytes));
                CUDA_CHECK(cudaFuncSetAttribute(
                    qsa_attention_pair_batched_kernel<QsaKvFormat::K8V4, 1>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, PairSharedLayout::bytes));
            }
        }
        for (const void* kernel : kernels) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            SharedLayout::bytes));
        }
    });
}

template <QsaKvFormat Format, int KvHeads>
void launch(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
            const int32_t* positions, const int32_t* selected, const int32_t* counts,
            const int32_t* block_tables, int32_t max_pages_per_seq, int32_t tokens_per_seq,
            bool allow_pair, int32_t tokens, int32_t splits, float* part_o, float* part_ml,
            __nv_bfloat16* out, cudaStream_t stream) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale};
    const dim3 grid(static_cast<unsigned>(splits), Geometry::kKvHeads,
                    static_cast<unsigned>(tokens));
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, KvHeads, true, false>, grid,
                              dim3(kThreads), SharedLayout::bytes, stream, planes, q, qkv,
                              positions, selected, counts, block_tables, max_pages_per_seq,
                              tokens_per_seq, splits, part_o, part_ml, out, KvPlanes{},
                              static_cast<const SpecTreeDesc*>(nullptr)));
        CUDA_CHECK(pdl_launch(qsa_attention_merge_kernel<Format, KvHeads>,
                              dim3(static_cast<unsigned>(tokens * Geometry::kHeads)),
                              dim3(kMergeThreads), 0, stream, static_cast<const float*>(part_o),
                              static_cast<const float*>(part_ml), splits, qkv, out));
    } else if constexpr (kHalfGroup && Format != QsaKvFormat::BF16) {
        if (allow_pair && tokens >= 2) {
            const dim3 pair_grid(static_cast<unsigned>((tokens + 1) / 2), Geometry::kKvHeads, 1u);
            if constexpr (Format == QsaKvFormat::K8V8) {
                if (tokens >= kPairK8V8LongMinTokens) {
                    CUDA_CHECK(pdl_launch(
                        qsa_attention_pair_k8v8_kernel<KvHeads, kPairK8V8LongChunkKeys>, pair_grid,
                        dim3(kThreads), PairK8V8SharedLayout<kPairK8V8LongChunkKeys>::bytes, stream,
                        planes, q, qkv, positions, selected, counts, block_tables, tokens, out));
                } else {
                    CUDA_CHECK(pdl_launch(
                        qsa_attention_pair_k8v8_kernel<KvHeads, kPairK8V8ShortChunkKeys>, pair_grid,
                        dim3(kThreads), PairK8V8SharedLayout<kPairK8V8ShortChunkKeys>::bytes,
                        stream, planes, q, qkv, positions, selected, counts, block_tables, tokens,
                        out));
                }
            } else {
                qsa_attention_pair_kernel<Format, KvHeads><<<
                    pair_grid, dim3(kThreads), PairSharedLayout::bytes, stream>>>(
                    planes, q, qkv, positions, selected, counts, block_tables, tokens, out);
            }
        } else {
            CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, KvHeads, false, false>, grid,
                                  dim3(kThreads), SharedLayout::bytes, stream, planes, q, qkv,
                                  positions, selected, counts, block_tables, max_pages_per_seq,
                                  tokens_per_seq, 1, static_cast<float*>(nullptr),
                                  static_cast<float*>(nullptr), out, KvPlanes{},
                                  static_cast<const SpecTreeDesc*>(nullptr)));
        }
    } else {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, KvHeads, false, false>, grid,
                              dim3(kThreads), SharedLayout::bytes, stream, planes, q, qkv,
                              positions, selected, counts, block_tables, max_pages_per_seq,
                              tokens_per_seq, 1, static_cast<float*>(nullptr),
                              static_cast<float*>(nullptr), out, KvPlanes{},
                              static_cast<const SpecTreeDesc*>(nullptr)));
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int KvHeads>
void dispatch_format(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                     const int32_t* positions, const int32_t* selected, const int32_t* counts,
                     const int32_t* block_tables, int32_t max_pages_per_seq,
                     int32_t tokens_per_seq, bool allow_pair, int32_t tokens, int32_t splits,
                     float* part_o, float* part_ml, __nv_bfloat16* out, cudaStream_t stream) {
    if (cache.format == QsaKvFormat::K8V4) {
        launch<QsaKvFormat::K8V4, KvHeads>(cache, q, qkv, positions, selected, counts, block_tables,
                                           max_pages_per_seq, tokens_per_seq, allow_pair, tokens,
                                           splits, part_o, part_ml, out, stream);
    } else if (cache.format == QsaKvFormat::K8V8) {
        launch<QsaKvFormat::K8V8, KvHeads>(cache, q, qkv, positions, selected, counts, block_tables,
                                           max_pages_per_seq, tokens_per_seq, allow_pair, tokens,
                                           splits, part_o, part_ml, out, stream);
    } else {
        launch<QsaKvFormat::BF16, KvHeads>(cache, q, qkv, positions, selected, counts, block_tables,
                                           max_pages_per_seq, tokens_per_seq, allow_pair, tokens,
                                           splits, part_o, part_ml, out, stream);
    }
}

}  // namespace

namespace {

int32_t current_device_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 170;
    static std::array<std::atomic<int32_t>, 16> cached{};
    if (dev >= 0 && dev < 16) {
        const int32_t v = cached[std::size_t(dev)].load(std::memory_order_relaxed);
        if (v > 0) return v;
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cached[std::size_t(dev)].store(sms, std::memory_order_relaxed);
            return sms;
        }
        return 170;
    }
    int sms = 0;
    return (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0)
               ? sms
               : 170;
}

}  // namespace

int32_t qsa_attention_splits(int32_t tokens, int32_t kv_heads) {
    if (kv_heads != 1 && kv_heads != 2) {
        throw std::invalid_argument("qsa_attention_splits: kv_heads must be 1 or 2");
    }
    if (tokens > kSplitTokenLimit) return 1;
    // ~2 CTAs per SM across local KV heads: tokens * splits * kv_heads ~ 2 * sm_count (capped at 33).
    const int32_t sms    = current_device_sm_count();
    const int32_t target = (kv_heads == 1) ? (2 * sms) : sms;
    const int32_t want   = (target + tokens - 1) / tokens;
    return std::clamp(want, 1, kMaxSplits);
}

static std::size_t split_workspace_bytes(int32_t tokens, int32_t splits, int32_t kv_heads) {
    if (splits <= 1) return 0;
    const std::size_t units = static_cast<std::size_t>(tokens) *
                              static_cast<std::size_t>(kv_heads) * splits * qsa::kGroup;
    return units * (kD + 2) * sizeof(float);
}

size_t qsa_attention_workspace_bytes(int32_t max_tokens, int32_t kv_heads) {
    if (kv_heads != 1 && kv_heads != 2) {
        throw std::invalid_argument("qsa_attention_workspace_bytes: kv_heads must be 1 or 2");
    }
    // Enough for every call with 1..max_tokens tokens (splits shrink as T grows, so the
    // requirement is not monotonic in T).
    std::size_t bytes = 0;
    for (int32_t t = 1; t <= std::min(max_tokens, kSplitTokenLimit); ++t) {
        bytes = std::max(bytes, split_workspace_bytes(t, qsa_attention_splits(t, kv_heads), kv_heads));
    }
    return bytes;
}

void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const int32_t* positions, const int32_t* selected, const int32_t* counts,
                   int32_t tokens, void* workspace, size_t workspace_bytes, __nv_bfloat16* out,
                   cudaStream_t stream, const int32_t* block_table) {
    if (tokens <= 0) return;
    if (cache.kv_heads != 1 && cache.kv_heads != 2) {
        throw std::invalid_argument("qsa_attention: kv_heads must be 1 or 2");
    }
    init_attention_attributes();
    const int32_t splits = qsa_attention_splits(tokens, cache.kv_heads);
    float* part_o  = nullptr;
    float* part_ml = nullptr;
    if (splits > 1) {
        if (workspace_bytes < split_workspace_bytes(tokens, splits, cache.kv_heads)) {
            throw std::invalid_argument("qsa_attention: workspace too small");
        }
        const std::size_t units = static_cast<std::size_t>(tokens) *
                                  static_cast<std::size_t>(cache.kv_heads) * splits * qsa::kGroup;
        part_o  = static_cast<float*>(workspace);
        part_ml = part_o + units * kD;
    }
    if (cache.kv_heads == 2) {
        dispatch_format<2>(cache, q, qkv, positions, selected, counts, block_table, 0, 0, true,
                           tokens, splits, part_o, part_ml, out, stream);
    } else {
        dispatch_format<1>(cache, q, qkv, positions, selected, counts, block_table, 0, 0, true,
                           tokens, splits, part_o, part_ml, out, stream);
    }
}

void qsa_attention_batched(const QsaKvCache& cache, const __nv_bfloat16* q,
                           const __nv_bfloat16* qkv, const int32_t* positions,
                           const int32_t* selected, const int32_t* counts,
                           const int32_t* block_tables, int32_t max_pages_per_seq,
                           int32_t B, int32_t T_per_seq, void* workspace, size_t workspace_bytes,
                           __nv_bfloat16* out, cudaStream_t stream) {
    if (B <= 0 || T_per_seq <= 0) return;
    if (cache.kv_heads != 1 && cache.kv_heads != 2) {
        throw std::invalid_argument("qsa_attention_batched: kv_heads must be 1 or 2");
    }
    init_attention_attributes();
    const int32_t total_tokens = B * T_per_seq;
    const int32_t splits       = qsa_attention_splits(total_tokens, cache.kv_heads);
    if constexpr (kHalfGroup) {
        if (splits == 1 && T_per_seq >= 2 &&
            (cache.format == QsaKvFormat::K8V8 || cache.format == QsaKvFormat::K8V4)) {
            const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale};
            const dim3 pair_grid(static_cast<unsigned>((T_per_seq + 1) / 2),
                                 static_cast<unsigned>(cache.kv_heads),
                                 static_cast<unsigned>(B));
            const std::size_t smem = (cache.format == QsaKvFormat::K8V8)
                                         ? PairSharedLayout::bytes_k8v8
                                         : PairSharedLayout::bytes;
            if (cache.format == QsaKvFormat::K8V8) {
                if (cache.kv_heads == 2) {
                    CUDA_CHECK(pdl_launch(qsa_attention_pair_batched_kernel<QsaKvFormat::K8V8, 2>,
                                          pair_grid, dim3(kThreads), smem, stream, planes, q, qkv,
                                          positions, selected, counts, block_tables,
                                          max_pages_per_seq, T_per_seq, out));
                } else {
                    CUDA_CHECK(pdl_launch(qsa_attention_pair_batched_kernel<QsaKvFormat::K8V8, 1>,
                                          pair_grid, dim3(kThreads), smem, stream, planes, q, qkv,
                                          positions, selected, counts, block_tables,
                                          max_pages_per_seq, T_per_seq, out));
                }
            } else {
                if (cache.kv_heads == 2) {
                    CUDA_CHECK(pdl_launch(qsa_attention_pair_batched_kernel<QsaKvFormat::K8V4, 2>,
                                          pair_grid, dim3(kThreads), smem, stream, planes, q, qkv,
                                          positions, selected, counts, block_tables,
                                          max_pages_per_seq, T_per_seq, out));
                } else {
                    CUDA_CHECK(pdl_launch(qsa_attention_pair_batched_kernel<QsaKvFormat::K8V4, 1>,
                                          pair_grid, dim3(kThreads), smem, stream, planes, q, qkv,
                                          positions, selected, counts, block_tables,
                                          max_pages_per_seq, T_per_seq, out));
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    float* part_o  = nullptr;
    float* part_ml = nullptr;
    if (splits > 1) {
        if (workspace_bytes < split_workspace_bytes(total_tokens, splits, cache.kv_heads)) {
            throw std::invalid_argument("qsa_attention_batched: workspace too small");
        }
        const std::size_t units = static_cast<std::size_t>(total_tokens) *
                                  static_cast<std::size_t>(cache.kv_heads) * splits * qsa::kGroup;
        part_o  = static_cast<float*>(workspace);
        part_ml = part_o + units * kD;
    }
    if (cache.kv_heads == 2) {
        dispatch_format<2>(cache, q, qkv, positions, selected, counts, block_tables,
                           max_pages_per_seq, T_per_seq, false, total_tokens, splits, part_o,
                           part_ml, out, stream);
    } else {
        dispatch_format<1>(cache, q, qkv, positions, selected, counts, block_tables,
                           max_pages_per_seq, T_per_seq, false, total_tokens, splits, part_o,
                           part_ml, out, stream);
    }
}

void qsa_attention_packed(const QsaKvCache& cache, const __nv_bfloat16* q,
                          const __nv_bfloat16* qkv, const int32_t* positions,
                          const int32_t* selected, const int32_t* counts,
                          const QsaPackedSeqTable& table, void* workspace, size_t workspace_bytes,
                          __nv_bfloat16* out, cudaStream_t stream) {
    if (table.num_seqs <= 0) return;
    if (table.num_seqs > kQsaMaxPackedSeqs) {
        throw std::invalid_argument("qsa_attention_packed: num_seqs exceeds kQsaMaxPackedSeqs");
    }
    if (cache.kv_heads != 1 && cache.kv_heads != 2) {
        throw std::invalid_argument("qsa_attention_packed: kv_heads must be 1 or 2");
    }
    init_attention_attributes();
    int32_t max_tk = 0;
    for (int32_t si = 0; si < table.num_seqs; ++si) {
        max_tk = std::max(max_tk, table.seqs[si].length);
    }
    if (max_tk <= 0) return;
    if constexpr (kHalfGroup) {
        if (cache.format == QsaKvFormat::K8V8 || cache.format == QsaKvFormat::K8V4) {
            const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale};
            const dim3 pair_grid(static_cast<unsigned>((max_tk + 1) / 2),
                                 static_cast<unsigned>(cache.kv_heads),
                                 static_cast<unsigned>(table.num_seqs));
            const std::size_t smem = (cache.format == QsaKvFormat::K8V8)
                                         ? PairSharedLayout::bytes_k8v8
                                         : PairSharedLayout::bytes;
            if (cache.format == QsaKvFormat::K8V8) {
                constexpr std::size_t kK8V8Smem =
                    PairK8V8SharedLayout<kPairK8V8ShortChunkKeys>::bytes;
                if (cache.kv_heads == 2) {
                    CUDA_CHECK(pdl_launch(
                        qsa_attention_pair_packed_k8v8_kernel<2, kPairK8V8ShortChunkKeys>,
                        pair_grid, dim3(kThreads), kK8V8Smem, stream, planes, q, qkv, positions,
                        selected, counts, table, out));
                } else {
                    CUDA_CHECK(pdl_launch(
                        qsa_attention_pair_packed_k8v8_kernel<1, kPairK8V8ShortChunkKeys>,
                        pair_grid, dim3(kThreads), kK8V8Smem, stream, planes, q, qkv, positions,
                        selected, counts, table, out));
                }
            } else {
                if (cache.kv_heads == 2) {
                    qsa_attention_pair_packed_kernel<QsaKvFormat::K8V4, 2>
                        <<<pair_grid, dim3(kThreads), smem, stream>>>(
                            planes, q, qkv, positions, selected, counts, table, out);
                } else {
                    qsa_attention_pair_packed_kernel<QsaKvFormat::K8V4, 1>
                        <<<pair_grid, dim3(kThreads), smem, stream>>>(
                            planes, q, qkv, positions, selected, counts, table, out);
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    const int64_t qkv_ld = cache.kv_heads == 2 ? qsa::TpGeometry<2>::kQkvLd
                                               : qsa::TpGeometry<1>::kQkvLd;
    const int64_t out_ld = cache.kv_heads == 2 ? qsa::TpGeometry<2>::kOutLd
                                               : qsa::TpGeometry<1>::kOutLd;
    const int64_t q_ld   = static_cast<int64_t>(cache.kv_heads * qsa::kGroup) * kD;
    for (int32_t si = 0; si < table.num_seqs; ++si) {
        const auto& desc = table.seqs[si];
        if (desc.length <= 0) continue;
        const int32_t* seq_sel =
            selected != nullptr ? (selected + static_cast<int64_t>(desc.offset) * qsa::kTopBlocks)
                                : nullptr;
        const int32_t* seq_cnt = counts != nullptr ? (counts + desc.offset) : nullptr;
        qsa_attention(cache, q + static_cast<int64_t>(desc.offset) * q_ld,
                      qkv + static_cast<int64_t>(desc.offset) * qkv_ld, positions + desc.offset,
                      seq_sel, seq_cnt, desc.length, workspace, workspace_bytes,
                      out + static_cast<int64_t>(desc.offset) * out_ld, stream, desc.block_table);
    }
}

namespace {

template <QsaKvFormat Format, int KvHeads>
void launch_tree_attn(const QsaKvCache& cache, const QsaKvCache& tree_kv, const __nv_bfloat16* q,
                      const __nv_bfloat16* qkv, const int32_t* positions,
                      const SpecTreeDesc* tree_dev, const int32_t* selected, const int32_t* counts,
                      const int32_t* block_table, int32_t M, int32_t splits, float* part_o,
                      float* part_ml, __nv_bfloat16* out, cudaStream_t stream) {
    using Geometry = qsa::TpGeometry<KvHeads>;
    const KvPlanes planes{cache.k, cache.v, cache.k_scale, cache.v_scale};
    const KvPlanes tplanes{tree_kv.k, tree_kv.v, tree_kv.k_scale, tree_kv.v_scale};
    const dim3 grid(static_cast<unsigned>(splits), Geometry::kKvHeads, static_cast<unsigned>(M));
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, KvHeads, true, true>, grid,
                              dim3(kThreads), SharedLayout::bytes, stream, planes, q, qkv,
                              positions, selected, counts, block_table, 0, 0, splits, part_o,
                              part_ml, out, tplanes, tree_dev));
        CUDA_CHECK(pdl_launch(qsa_attention_merge_kernel<Format, KvHeads>,
                              dim3(static_cast<unsigned>(M * Geometry::kHeads)),
                              dim3(kMergeThreads), 0, stream, static_cast<const float*>(part_o),
                              static_cast<const float*>(part_ml), splits, qkv, out));
    } else {
        CUDA_CHECK(pdl_launch(qsa_attention_kernel<Format, KvHeads, false, true>, grid,
                              dim3(kThreads), SharedLayout::bytes, stream, planes, q, qkv,
                              positions, selected, counts, block_table, 0, 0, 1,
                              static_cast<float*>(nullptr), static_cast<float*>(nullptr), out,
                              tplanes, tree_dev));
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int KvHeads>
void dispatch_tree_format(const QsaKvCache& cache, const QsaKvCache& tree_kv,
                          const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                          const int32_t* positions, const SpecTreeDesc* tree_dev,
                          const int32_t* selected, const int32_t* counts,
                          const int32_t* block_table, int32_t M, int32_t splits, float* part_o,
                          float* part_ml, __nv_bfloat16* out, cudaStream_t stream) {
    if (cache.format == QsaKvFormat::K8V4) {
        launch_tree_attn<QsaKvFormat::K8V4, KvHeads>(cache, tree_kv, q, qkv, positions, tree_dev,
                                                     selected, counts, block_table, M, splits,
                                                     part_o, part_ml, out, stream);
    } else if (cache.format == QsaKvFormat::K8V8) {
        launch_tree_attn<QsaKvFormat::K8V8, KvHeads>(cache, tree_kv, q, qkv, positions, tree_dev,
                                                     selected, counts, block_table, M, splits,
                                                     part_o, part_ml, out, stream);
    } else {
        launch_tree_attn<QsaKvFormat::BF16, KvHeads>(cache, tree_kv, q, qkv, positions, tree_dev,
                                                     selected, counts, block_table, M, splits,
                                                     part_o, part_ml, out, stream);
    }
}

}  // namespace

void qsa_attention_tree(const QsaKvCache& cache, const QsaKvCache& tree_kv,
                        const __nv_bfloat16* q, const __nv_bfloat16* qkv, const int32_t* positions,
                        const SpecTreeDesc* tree_dev, const int32_t* selected,
                        const int32_t* counts, int32_t M, void* workspace, size_t workspace_bytes,
                        __nv_bfloat16* out, cudaStream_t stream, const int32_t* block_table) {
    if (M <= 0) return;
    if (cache.kv_heads != 1 && cache.kv_heads != 2) {
        throw std::invalid_argument("qsa_attention_tree: kv_heads must be 1 or 2");
    }
    init_attention_attributes();
    const int32_t splits = qsa_attention_splits(M, cache.kv_heads);
    float* part_o        = nullptr;
    float* part_ml       = nullptr;
    if (splits > 1) {
        if (workspace_bytes < split_workspace_bytes(M, splits, cache.kv_heads)) {
            throw std::invalid_argument("qsa_attention_tree: workspace too small");
        }
        const std::size_t units = static_cast<std::size_t>(M) *
                                  static_cast<std::size_t>(cache.kv_heads) * splits * qsa::kGroup;
        part_o  = static_cast<float*>(workspace);
        part_ml = part_o + units * kD;
    }
    if (cache.kv_heads == 2) {
        dispatch_tree_format<2>(cache, tree_kv, q, qkv, positions, tree_dev, selected, counts,
                                block_table, M, splits, part_o, part_ml, out, stream);
    } else {
        dispatch_tree_format<1>(cache, tree_kv, q, qkv, positions, tree_dev, selected, counts,
                                block_table, M, splits, part_o, part_ml, out, stream);
    }
}

}  // namespace qwengine::kernels
