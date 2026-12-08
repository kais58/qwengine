// TP=2 col-parallel lm_head local Top-K extraction and bit-identical merged Top-K sampling.
// Both kernels are zero-host-sync, deterministic, and CUDA-graph capturable.

#include "core/device.h"
#include "kernels/common/pdl.cuh"
#include "kernels/head/head.h"
#include "kernels/head/sampling_device.cuh"

#include <climits>
#include <cmath>
#include <cstdint>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr int kLocalTopKThreads = 256;
constexpr int kLocalTopKWarps   = kLocalTopKThreads / 32;

inline std::int32_t choose_local_topk_splits(std::int32_t T, std::int32_t V_local,
                                             const unsigned long long* split_ws) noexcept {
    if (split_ws == nullptr || T <= 0 || T > 24 || V_local < 4096) return 1;
    std::int32_t splits = 1;
    if (T == 1) splits = 32;
    else if (T <= 3) splits = 16;
    else if (T <= 8) splits = 8;
    else if (T <= 16) splits = 4;
    else splits = 2;
    // Keep at least 1024 elements per split so every CTA does useful work.
    while (splits > 1 && V_local / splits < 1024) splits >>= 1;
    return splits;
}

__host__ __device__ __forceinline__ float head_merged_uniform(std::uint64_t seed,
                                                              std::uint64_t step_counter,
                                                              std::int32_t row) {
    std::uint64_t key = seed;
    key = sampling_splitmix64(key ^ (step_counter * 0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row)) *
               0x2545F4914F6CDD1Dull));
    const std::uint32_t bits = static_cast<std::uint32_t>(key >> 40);  // 24 bits in [0, 1)
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ unsigned long long entry_to_key(LocalTopKEntry e) {
    if (e.token_id < 0 || e.token_id == INT_MAX || ::isnan(e.logit)) return 0ull;
    return sampling_sort_key(e.logit, e.token_id);
}

template <bool Batched, bool SplitOut>
__global__ __launch_bounds__(kLocalTopKThreads) void head_local_topk_kernel(
    const float* __restrict__ logits, std::int32_t V_local, std::int32_t vocab_offset,
    std::int32_t K, std::int32_t num_splits, const SamplingConfig* __restrict__ cfgs,
    const std::uint32_t* __restrict__ token_counts_single,
    const std::uint32_t* const* __restrict__ token_counts_per_row,
    LocalTopKEntry* __restrict__ out_topk, unsigned long long* __restrict__ split_ws,
    const std::int32_t* __restrict__ drafts, std::int32_t verify_width) {
    const int split_id = SplitOut ? static_cast<int>(blockIdx.x) : 0;
    const int t        = SplitOut ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int warp     = static_cast<int>(threadIdx.x) >> 5;
    const int lane     = static_cast<int>(threadIdx.x) & 31;

    pdl_trigger();
    pdl_wait();
    logits               = pdl_coherent(logits);
    cfgs                 = pdl_coherent(cfgs);
    token_counts_single  = pdl_coherent(token_counts_single);
    token_counts_per_row = pdl_coherent(token_counts_per_row);
    drafts               = pdl_coherent(drafts);

    const SamplingConfig* cfg_ptr = (cfgs == nullptr) ? nullptr : (Batched ? (cfgs + t) : cfgs);
    const float pres              = cfg_ptr != nullptr ? cfg_ptr->presence_penalty : 0.0f;
    const float freq              = cfg_ptr != nullptr ? cfg_ptr->frequency_penalty : 0.0f;
    const bool penalties          = (pres != 0.0f || freq != 0.0f);

    const std::uint32_t* counts_u32 = nullptr;
    const std::int32_t* counts_i32  = nullptr;
    if (penalties) {
        if constexpr (Batched) {
            counts_u32 = token_counts_per_row != nullptr ? token_counts_per_row[t] : nullptr;
        } else {
            counts_u32 = token_counts_single;
        }
        if (counts_u32 == nullptr && cfg_ptr != nullptr) {
            counts_i32 = cfg_ptr->token_counts;
        }
    }

    const int col              = drafts && penalties ? t % verify_width : 0;
    const int cap              = V_local < K ? V_local : K;
    const float* const row_ptr = logits + static_cast<std::int64_t>(t) * V_local;

    const int split_len =
        SplitOut ? ((((V_local + num_splits - 1) / num_splits) + 3) & ~3) : V_local;
    const int v_begin = SplitOut ? (split_id * split_len) : 0;
    const int v_end   = SplitOut ? min(V_local, v_begin + split_len) : V_local;

    auto adjust_penalty = [&](float x, int global_id) -> float {
        if (::isnan(x)) return -CUDART_INF_F;
        std::uint32_t cnt = 0u;
        if (counts_u32 != nullptr) {
            cnt = counts_u32[global_id];
        } else if (counts_i32 != nullptr) {
            const std::int32_t c = counts_i32[global_id];
            cnt                  = c > 0 ? static_cast<std::uint32_t>(c) : 0u;
        }
        for (int j = 0; j < col; ++j) cnt += drafts[t - col + j] == global_id;
        if (cnt > 0u) x -= pres;
        if (freq != 0.0f) x -= freq * static_cast<float>(cnt);
        return x;
    };

    const bool vec_ok =
        ((V_local & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(row_ptr) & 15u) == 0u);
    // When penalties are non-negative, adjusted_x <= raw_x always holds, so the raw-logit
    // float4 threshold pre-filter is 100% exact and skips token_counts reads on >99% of vocab.
    const bool prefilter_ok = !penalties || (pres >= 0.0f && freq >= 0.0f);

    unsigned long long top20  = 0ull;
    unsigned long long thresh = 0ull;
    float thresh_f            = -CUDART_INF_F;

    if (vec_ok && prefilter_ok) {
        constexpr int kWarpFloats  = 128;  // 32 lanes * 4 floats
        constexpr int kBlockFloats = kLocalTopKWarps * kWarpFloats;  // 1024 floats
        for (int base = v_begin + warp * kWarpFloats; base < v_end; base += kBlockFloats) {
            const int v0      = base + lane * 4;
            const bool active = (v0 < v_end);
            const float4 fv   = active ? *reinterpret_cast<const float4*>(row_ptr + v0)
                                       : make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F,
                                                     -CUDART_INF_F);
            const float max4 = fmaxf(fmaxf(fv.x, fv.y), fmaxf(fv.z, fv.w));
            const bool hit   = active && ((thresh == 0ull) || (thresh_f == -CUDART_INF_F) ||
                                        (max4 >= thresh_f));
            if (__any_sync(0xffffffffu, hit)) {
                const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    unsigned long long key = 0ull;
                    if (active) {
                        const int gid = vocab_offset + v0 + c;
                        const float x = penalties
                                            ? adjust_penalty(vals[c], gid)
                                            : (::isnan(vals[c]) ? -CUDART_INF_F : vals[c]);
                        key           = sampling_sort_key(x, gid);
                    }
                    if (__any_sync(0xffffffffu, key > thresh)) {
                        top20    = sampling_warp_merge_top20_from32(top20, key, cap, lane);
                        thresh   = __shfl_sync(0xffffffffu, top20, cap - 1);
                        thresh_f = (thresh == 0ull) ? -CUDART_INF_F : sampling_key_float(thresh);
                    }
                }
            }
        }
    } else {
        for (int chunk = v_begin + warp * 32; chunk < v_end; chunk += kLocalTopKThreads) {
            const int v            = chunk + lane;
            unsigned long long key = 0ull;
            if (v < v_end) {
                const int global_id = vocab_offset + v;
                const float raw     = row_ptr[v];
                const float x       = penalties ? adjust_penalty(raw, global_id)
                                                : (::isnan(raw) ? -CUDART_INF_F : raw);
                key                 = sampling_sort_key(x, global_id);
            }
            if (__any_sync(0xffffffffu, key > thresh)) {
                top20  = sampling_warp_merge_top20_from32(top20, key, cap, lane);
                thresh = __shfl_sync(0xffffffffu, top20, cap - 1);
            }
        }
    }

    __shared__ unsigned long long smem[kLocalTopKWarps][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < kLocalTopKWarps; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if constexpr (SplitOut) {
            if (lane < kSamplerCandidateCap) {
                split_ws[(static_cast<std::size_t>(t) * num_splits + split_id) *
                             kSamplerCandidateCap +
                         lane] = merged;
            }
        } else {
            if (lane < K) {
                LocalTopKEntry entry;
                if (lane < V_local && merged != 0ull) {
                    entry.logit    = sampling_key_float(merged);
                    entry.token_id = sampling_key_index(merged);
                } else {
                    entry.logit    = -CUDART_INF_F;
                    entry.token_id = INT_MAX;
                }
                out_topk[static_cast<std::size_t>(t) * K + lane] = entry;
            }
        }
    }
}

__global__ __launch_bounds__(256) void head_local_topk_merge_kernel(
    const unsigned long long* __restrict__ split_ws, std::int32_t V_local, std::int32_t K,
    std::int32_t num_splits, LocalTopKEntry* __restrict__ out_topk) {
    const int t    = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..7
    const int lane = static_cast<int>(threadIdx.x) & 31;

    pdl_trigger();
    pdl_wait();
    split_ws = pdl_coherent(split_ws);

    const unsigned long long* row_splits =
        split_ws + static_cast<std::size_t>(t) * num_splits * kSamplerCandidateCap;

    unsigned long long top20 = 0ull;
    for (int s = warp; s < num_splits; s += 8) {
        const unsigned long long cand =
            (lane < kSamplerCandidateCap) ? row_splits[s * kSamplerCandidateCap + lane] : 0ull;
        top20 = sampling_warp_merge_top20(top20, cand, lane);
    }

    __shared__ unsigned long long smem[8][kSamplerCandidateCap];
    if (lane < kSamplerCandidateCap) smem[warp][lane] = top20;
    __syncthreads();

    if (warp == 0) {
        unsigned long long merged = (lane < kSamplerCandidateCap) ? smem[0][lane] : 0ull;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            const unsigned long long cand = (lane < kSamplerCandidateCap) ? smem[w][lane] : 0ull;
            merged                        = sampling_warp_merge_top20(merged, cand, lane);
        }
        if (lane < K) {
            LocalTopKEntry entry;
            if (lane < V_local && merged != 0ull) {
                entry.logit    = sampling_key_float(merged);
                entry.token_id = sampling_key_index(merged);
            } else {
                entry.logit    = -CUDART_INF_F;
                entry.token_id = INT_MAX;
            }
            out_topk[static_cast<std::size_t>(t) * K + lane] = entry;
        }
    }
}

template <bool Batched>
__global__ __launch_bounds__(32) void head_sample_from_merged_topk_kernel(
    const LocalTopKEntry* __restrict__ local_topk, const LocalTopKEntry* __restrict__ peer_topk,
    std::int32_t K, const SamplingConfig* __restrict__ cfgs, std::uint64_t seed_single,
    const std::uint64_t* __restrict__ seeds_per_row,
    const std::uint64_t* __restrict__ step_counters, std::int32_t* __restrict__ sampled_tokens,
    float* __restrict__ sampled_probs) {
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    const std::size_t base = static_cast<std::size_t>(t) * K;
    const unsigned long long k_local =
        (lane < K) ? entry_to_key(local_topk[base + lane]) : 0ull;
    const unsigned long long k_peer =
        (lane < K) ? entry_to_key(peer_topk[base + lane]) : 0ull;

    // Sort local_topk descending, then merge peer_topk (exact total order on distinct 64-bit keys:
    // higher logit first, lower token_id breaks ties -> bit-identical regardless of rank order).
    unsigned long long merged = sampling_warp_sort32_desc(k_local, lane);
    merged                    = sampling_warp_merge_top20(merged, k_peer, lane);

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    if (lane < K) {
        if (merged != 0ull) {
            cand_val[lane] = sampling_key_float(merged);
            cand_idx[lane] = sampling_key_index(merged);
        } else {
            cand_val[lane] = -CUDART_INF_F;
            cand_idx[lane] = -1;
        }
    }
    __syncwarp();

    if (lane != 0) return;

    SamplingConfig cfg{};
    if (cfgs != nullptr) {
        cfg = Batched ? cfgs[t] : *cfgs;
    }

    int n = K;
    if (cfg.top_k > 0 && cfg.top_k < n) n = cfg.top_k;
    while (n > 1 && cand_idx[n - 1] < 0) --n;

    if (!(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(cand_val[0])) {
        sampled_tokens[t] = cand_idx[0];
        if (sampled_probs != nullptr) sampled_probs[t] = 1.0f;
        return;
    }

    const float inv_temp = 1.0f / cfg.temperature;
    const float max_v    = cand_val[0];
    float sum            = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float e = expf((cand_val[j] - max_v) * inv_temp);
        prob[j]       = e;
        sum += e;
    }

    const float e0           = prob[0];
    const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
    const bool top_p_active  = (cfg.top_p < 1.0f);
    const float top_p_target = cfg.top_p * sum;
    float cum                = 0.0f;
    int support              = 0;
    for (int j = 0; j < n; ++j) {
        if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) break;
        cum += prob[j];
        support = j + 1;
        if (top_p_active && cum >= top_p_target) break;
    }
    if (support < 1) support = 1;

    float ssum = 0.0f;
    for (int j = 0; j < support; ++j) ssum += prob[j];
    const float inv_s = 1.0f / ssum;
    for (int j = 0; j < support; ++j) prob[j] *= inv_s;

    std::uint64_t row_seed = seed_single;
    std::uint64_t row_step = 0ull;
    if constexpr (Batched) {
        row_seed = seeds_per_row != nullptr ? seeds_per_row[t] : static_cast<std::uint64_t>(cfg.seed);
        row_step = step_counters != nullptr ? step_counters[t] : 0ull;
    } else {
        row_step = step_counters != nullptr ? *step_counters : 0ull;
    }

    const float u = head_merged_uniform(row_seed, row_step, t);
    float acc     = 0.0f;
    int picked_j  = support - 1;
    for (int j = 0; j < support; ++j) {
        acc += prob[j];
        if (u < acc) {
            picked_j = j;
            break;
        }
    }
    sampled_tokens[t] = cand_idx[picked_j];
    if (sampled_probs != nullptr) sampled_probs[t] = prob[picked_j];
}

void validate_topk_args(const float* logits, std::int32_t T, std::int32_t V_local,
                        std::int32_t vocab_offset, std::int32_t K, const LocalTopKEntry* out_topk,
                        const char* what) {
    if (T < 0) throw std::invalid_argument(std::string(what) + ": T < 0");
    if (V_local <= 0 || vocab_offset < 0) {
        throw std::invalid_argument(std::string(what) + ": invalid V_local or vocab_offset");
    }
    if (K <= 0 || K > kSamplerCandidateCap) {
        throw std::invalid_argument(std::string(what) + ": K must be in [1, 20]");
    }
    if (T > 0 && (logits == nullptr || out_topk == nullptr)) {
        throw std::invalid_argument(std::string(what) + ": null logits or out_topk");
    }
}

void validate_merge_args(const LocalTopKEntry* local_topk, const LocalTopKEntry* peer_topk,
                         std::int32_t T, std::int32_t K, const std::int32_t* sampled_tokens,
                         const char* what) {
    if (T < 0) throw std::invalid_argument(std::string(what) + ": T < 0");
    if (K <= 0 || K > kSamplerCandidateCap) {
        throw std::invalid_argument(std::string(what) + ": K must be in [1, 20]");
    }
    if (T > 0 && (local_topk == nullptr || peer_topk == nullptr || sampled_tokens == nullptr)) {
        throw std::invalid_argument(std::string(what) + ": null input or output pointer");
    }
}

} // namespace

void head_local_topk(const float* logits, std::int32_t T, std::int32_t V_local,
                     std::int32_t vocab_offset, std::int32_t K, const SamplingConfig* cfg_dev,
                     const std::uint32_t* token_counts, LocalTopKEntry* out_topk,
                     cudaStream_t stream, const std::int32_t* drafts,
                     unsigned long long* split_ws) {
    validate_topk_args(logits, T, V_local, vocab_offset, K, out_topk, "head_local_topk");
    if (T == 0) return;
    const std::int32_t splits = choose_local_topk_splits(T, V_local, split_ws);
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(head_local_topk_kernel<false, true>,
                              dim3(static_cast<unsigned>(splits), static_cast<unsigned>(T)),
                              dim3(kLocalTopKThreads), 0, stream, logits, V_local, vocab_offset, K,
                              splits, cfg_dev, token_counts,
                              static_cast<const std::uint32_t* const*>(nullptr),
                              static_cast<LocalTopKEntry*>(nullptr), split_ws, drafts, T));
        CUDA_CHECK(pdl_launch(head_local_topk_merge_kernel, dim3(static_cast<unsigned>(T)),
                              dim3(256), 0, stream, static_cast<const unsigned long long*>(split_ws),
                              V_local, K, splits, out_topk));
    } else {
        CUDA_CHECK(pdl_launch(head_local_topk_kernel<false, false>, dim3(static_cast<unsigned>(T)),
                              dim3(kLocalTopKThreads), 0, stream, logits, V_local, vocab_offset, K,
                              1, cfg_dev, token_counts,
                              static_cast<const std::uint32_t* const*>(nullptr), out_topk,
                              static_cast<unsigned long long*>(nullptr), drafts, T));
    }
}

void head_local_topk_batched(const float* logits, std::int32_t T, std::int32_t V_local,
                             std::int32_t vocab_offset, std::int32_t K,
                             const SamplingConfig* cfgs_per_row,
                             const std::uint32_t* const* token_counts_per_row,
                             LocalTopKEntry* out_topk, cudaStream_t stream,
                             const std::int32_t* drafts, std::int32_t verify_width,
                             unsigned long long* split_ws) {
    validate_topk_args(logits, T, V_local, vocab_offset, K, out_topk, "head_local_topk_batched");
    if (verify_width < 1 || T % verify_width != 0) throw std::invalid_argument("invalid top-k row layout");
    if (T == 0) return;
    const std::int32_t splits = choose_local_topk_splits(T, V_local, split_ws);
    if (splits > 1) {
        CUDA_CHECK(pdl_launch(head_local_topk_kernel<true, true>,
                              dim3(static_cast<unsigned>(splits), static_cast<unsigned>(T)),
                              dim3(kLocalTopKThreads), 0, stream, logits, V_local, vocab_offset, K,
                              splits, cfgs_per_row, static_cast<const std::uint32_t*>(nullptr),
                              token_counts_per_row, static_cast<LocalTopKEntry*>(nullptr), split_ws,
                              drafts, verify_width));
        CUDA_CHECK(pdl_launch(head_local_topk_merge_kernel, dim3(static_cast<unsigned>(T)),
                              dim3(256), 0, stream, static_cast<const unsigned long long*>(split_ws),
                              V_local, K, splits, out_topk));
    } else {
        CUDA_CHECK(pdl_launch(head_local_topk_kernel<true, false>, dim3(static_cast<unsigned>(T)),
                              dim3(kLocalTopKThreads), 0, stream, logits, V_local, vocab_offset, K,
                              1, cfgs_per_row, static_cast<const std::uint32_t*>(nullptr),
                              token_counts_per_row, out_topk,
                              static_cast<unsigned long long*>(nullptr), drafts, verify_width));
    }
}

void head_sample_from_merged_topk(const LocalTopKEntry* local_topk,
                                  const LocalTopKEntry* peer_topk, std::int32_t T,
                                  std::int32_t K, const SamplingConfig* cfg_dev,
                                  std::uint64_t seed, const std::uint64_t* step_counter_dev,
                                  std::int32_t* sampled_tokens, float* sampled_probs,
                                  cudaStream_t stream) {
    validate_merge_args(local_topk, peer_topk, T, K, sampled_tokens,
                        "head_sample_from_merged_topk");
    if (T == 0) return;
    head_sample_from_merged_topk_kernel<false><<<static_cast<unsigned>(T), 32, 0, stream>>>(
        local_topk, peer_topk, K, cfg_dev, seed, nullptr, step_counter_dev, sampled_tokens,
        sampled_probs);
    CUDA_CHECK(cudaGetLastError());
}

void head_sample_from_merged_topk_batched(
    const LocalTopKEntry* local_topk, const LocalTopKEntry* peer_topk, std::int32_t T,
    std::int32_t K, const SamplingConfig* cfgs_per_row, const std::uint64_t* seeds_per_row,
    const std::uint64_t* step_counters_per_row, std::int32_t* sampled_tokens,
    float* sampled_probs, cudaStream_t stream) {
    validate_merge_args(local_topk, peer_topk, T, K, sampled_tokens,
                        "head_sample_from_merged_topk_batched");
    if (T == 0) return;
    head_sample_from_merged_topk_kernel<true><<<static_cast<unsigned>(T), 32, 0, stream>>>(
        local_topk, peer_topk, K, cfgs_per_row, 0ull, seeds_per_row, step_counters_per_row,
        sampled_tokens, sampled_probs);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace qwengine::kernels
