// TP=2 col-parallel lm_head local Top-K extraction and bit-identical merged Top-K sampling.
// Both kernels are zero-host-sync, deterministic, and CUDA-graph capturable.

#include "core/device.h"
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

constexpr int kLocalTopKThreads = 512;
constexpr int kLocalTopKWarps   = kLocalTopKThreads / 32;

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

template <bool Batched, bool TreeMode = false>
__global__ __launch_bounds__(kLocalTopKThreads) void head_local_topk_kernel(
    const float* __restrict__ logits, std::int32_t V_local, std::int32_t vocab_offset,
    std::int32_t K, const SamplingConfig* __restrict__ cfgs,
    const std::uint32_t* __restrict__ token_counts_single,
    const std::uint32_t* const* __restrict__ token_counts_per_row,
    LocalTopKEntry* __restrict__ out_topk, const std::int32_t* __restrict__ drafts,
    std::int32_t verify_width, const SpecTreeDesc* __restrict__ tree = nullptr) {
    const int t    = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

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

    int col = 0;
    std::int32_t tree_overlay[kSpecTreeMaxDepth];
    if constexpr (TreeMode) {
        if (penalties && tree != nullptr && t < tree->num_nodes) {
            const int d = tree->depth[t];
            col         = (d > 0 && d < kSpecTreeMaxDepth) ? d : 0;
            for (int dd = 1; dd <= col; ++dd) {
                tree_overlay[dd - 1] = tree->tokens[tree->ancestors[t][dd]];
            }
        }
    } else {
        col = drafts && penalties ? t % verify_width : 0;
    }
    const int cap          = V_local < K ? V_local : K;
    const std::int64_t row = static_cast<std::int64_t>(t) * V_local;

    unsigned long long top20 = 0ull;
    for (int chunk = warp * 32; chunk < V_local; chunk += kLocalTopKThreads) {
        const int v            = chunk + lane;
        unsigned long long key = 0ull;
        if (v < V_local) {
            float x            = logits[row + v];
            const int global_id = vocab_offset + v;
            if (::isnan(x)) {
                x = -CUDART_INF_F;
            } else if (penalties) {
                std::uint32_t cnt = 0u;
                if (counts_u32 != nullptr) {
                    cnt = counts_u32[global_id];
                } else if (counts_i32 != nullptr) {
                    const std::int32_t c = counts_i32[global_id];
                    cnt = c > 0 ? static_cast<std::uint32_t>(c) : 0u;
                }
                if constexpr (TreeMode) {
                    for (int j = 0; j < col; ++j) cnt += tree_overlay[j] == global_id;
                } else {
                    for (int j = 0; j < col; ++j) cnt += drafts[t - col + j] == global_id;
                }
                if (cnt > 0u) x -= pres;
                if (freq != 0.0f) x -= freq * static_cast<float>(cnt);
            }
            key = sampling_sort_key(x, global_id);
        }
        top20 = sampling_warp_merge_top20_from32(top20, key, cap, lane);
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
                     cudaStream_t stream, const std::int32_t* drafts) {
    validate_topk_args(logits, T, V_local, vocab_offset, K, out_topk, "head_local_topk");
    if (T == 0) return;
    head_local_topk_kernel<false><<<static_cast<unsigned>(T), kLocalTopKThreads, 0, stream>>>(
        logits, V_local, vocab_offset, K, cfg_dev, token_counts, nullptr, out_topk, drafts, T);
    CUDA_CHECK(cudaGetLastError());
}

void head_local_topk_batched(const float* logits, std::int32_t T, std::int32_t V_local,
                             std::int32_t vocab_offset, std::int32_t K,
                             const SamplingConfig* cfgs_per_row,
                             const std::uint32_t* const* token_counts_per_row,
                             LocalTopKEntry* out_topk, cudaStream_t stream, const std::int32_t* drafts, std::int32_t verify_width) {
    validate_topk_args(logits, T, V_local, vocab_offset, K, out_topk, "head_local_topk_batched");
    if (verify_width < 1 || T % verify_width != 0) throw std::invalid_argument("invalid top-k row layout");
    if (T == 0) return;
    head_local_topk_kernel<true, false><<<static_cast<unsigned>(T), kLocalTopKThreads, 0, stream>>>(
        logits, V_local, vocab_offset, K, cfgs_per_row, nullptr, token_counts_per_row, out_topk, drafts, verify_width);
    CUDA_CHECK(cudaGetLastError());
}

void head_local_topk_tree(const float* logits, std::int32_t M, std::int32_t V_local,
                          std::int32_t vocab_offset, std::int32_t K, const SamplingConfig* cfg_dev,
                          const SpecTreeDesc* tree_dev, LocalTopKEntry* out_topk,
                          cudaStream_t stream) {
    validate_topk_args(logits, M, V_local, vocab_offset, K, out_topk, "head_local_topk_tree");
    if (M == 0) return;
    head_local_topk_kernel<false, true><<<static_cast<unsigned>(M), kLocalTopKThreads, 0, stream>>>(
        logits, V_local, vocab_offset, K, cfg_dev, nullptr, nullptr, out_topk, nullptr, 1,
        tree_dev);
    CUDA_CHECK(cudaGetLastError());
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
