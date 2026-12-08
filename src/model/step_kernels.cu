#include "model/step_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/pdl.cuh"
#include "kernels/common/score_id_order.cuh"
#include "kernels/head/sampling_device.cuh"

#include <climits>
#include <cmath>
#include <math_constants.h>
#include <stdexcept>

namespace qwengine::model {
namespace {

__global__ void copy16_kernel(int4* dst, const int4* src, int n) {
  for (int i = int(threadIdx.x); i < n; i += int(blockDim.x)) dst[i] = src[i];
}

__global__ void finish_single_kernel(const StepInDev* in, StepOutDev* out) {
  if (threadIdx.x != 0) return;
  out->licensed_count = 1;
  out->accepted = 0;
  out->anchor = out->licensed[0];
  out->length = in->length + 1;
}

__global__ void set_commit_kernel(const StepOutDev* out, kernels::GdnStepControl* control) {
  if (threadIdx.x == 0) control->commit = out->accepted + 1;
}

__global__ void logit_gaps_kernel(const float* logits, StepOutDev* out) {
  __shared__ float first[256], second[256];
  const int lane = threadIdx.x;
  const float* row = logits + std::size_t(blockIdx.x) * dims::kVocab;
  float a = -INFINITY, b = -INFINITY;
  for (int i = lane; i < dims::kVocab; i += blockDim.x) {
    const float v = row[i];
    if (v >= a) { b = a; a = v; }
    else b = fmaxf(b, v);
  }
  first[lane] = a;
  second[lane] = b;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (lane < stride) {
      second[lane] = fmaxf(fminf(first[lane], first[lane + stride]),
                           fmaxf(second[lane], second[lane + stride]));
      first[lane] = fmaxf(first[lane], first[lane + stride]);
    }
    __syncthreads();
  }
  if (lane == 0) out->target_gap[blockIdx.x] = first[0] - second[0];
}

__global__ void mtp_transition_kernel(const StepInDev* in, const StepOutDev* out, int32_t T,
                                      StepScratch* scratch) {
  const int32_t A = out->accepted;
  const int j = threadIdx.x;
  if (j < T) scratch->alignment_ids[j] = j < A ? in->tokens[j + 1] : out->anchor;
  if (j < 4) scratch->ar_positions[j] = in->positions[0] + A + 1 + j;
  if (j == 0) scratch->bridge_pos = in->positions[0] + A;
}

__global__ void select_hidden_kernel(const float* src, const StepOutDev* out, float* dst) {
  const int32_t A = out->accepted;
  const float4* s = reinterpret_cast<const float4*>(src + std::size_t(A) * dims::kStreamHidden);
  float4* d = reinterpret_cast<float4*>(dst);
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < dims::kStreamHidden / 4;
       i += blockDim.x * gridDim.x)
    d[i] = s[i];
}

__global__ void select_mtp_qsa_kernel(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx,
                                      float* inj, const float* x_mtp, const StepOutDev* out,
                                      float* x_ar) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  constexpr int kXVecs    = dims::kStreamHidden / 4;                              // 2048 float4
  constexpr int kQVecs    = dims::kQsaAttnOut / 8;                                // 512 uint4
  constexpr int kQkvVecs  = dims::kQsaQProjRows / 8;                              // 1024 uint4
  constexpr int kQkvRowV  = dims::kQsaQkvRows / 8;                                // 1152 uint4
  constexpr int kIdxVecs  = (dims::kIndexerHeads * dims::kIndexerHeadDim) / 8;    // 64 uint4
  const int32_t A = kernels::pdl_coherent(out)->accepted;
  const int tid = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (tid < kXVecs) {
    reinterpret_cast<float4*>(x_ar)[tid] =
        reinterpret_cast<const float4*>(kernels::pdl_coherent(x_mtp))[std::size_t(A) * kXVecs + tid];
    return;
  }
  if (A == 0) return;
  int off = tid - kXVecs;
  if (off < kQVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q));
    v[off] = v[std::size_t(A) * kQVecs + off];
    return;
  }
  off -= kQVecs;
  if (off < kQkvVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(qkv));
    v[off] = v[std::size_t(A) * kQkvRowV + off];
    return;
  }
  off -= kQkvVecs;
  if (off < kIdxVecs) {
    auto* v = reinterpret_cast<uint4*>(kernels::pdl_coherent(q_idx));
    v[off] = v[std::size_t(A) * kIdxVecs + off];
    return;
  }
  if (off == kIdxVecs) {
    auto* v = reinterpret_cast<float4*>(kernels::pdl_coherent(inj));
    v[0] = v[A];
  }
}

__global__ void ar_advance_kernel(const float* src, float* dst, StepOutDev* out,
                                  StepScratch* scratch, int32_t slot) {
  if (dst != nullptr && src != nullptr) {
    const float4* s = reinterpret_cast<const float4*>(src);
    float4* d = reinterpret_cast<float4*>(dst);
    for (int t = threadIdx.x + blockIdx.x * blockDim.x; t < dims::kStreamHidden / 4;
         t += blockDim.x * gridDim.x)
      d[t] = s[t];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const int32_t tok = scratch->mtp_token[0];
    out->mtp_drafts[slot] = tok;
    scratch->ar_token[slot] = tok;
  }
}

__device__ __forceinline__ unsigned long long block_max_key_256(unsigned long long key) {
  __shared__ unsigned long long warp_keys[8];
  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long other = __shfl_down_sync(0xffffffffu, key, o);
    if (other > key) key = other;
  }
  if (lane == 0) warp_keys[warp] = key;
  __syncthreads();
  if (warp == 0) {
    key = lane < 8 ? warp_keys[lane] : 0ull;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const unsigned long long other = __shfl_down_sync(0xffffffffu, key, o);
      if (other > key) key = other;
    }
  }
  return key;
}

__device__ __forceinline__ unsigned long long scan_row_argmax_key(const float* row, int32_t vocab,
                                                                  int32_t block_idx,
                                                                  int32_t num_blocks) {
  unsigned long long best = 0ull;
  const int32_t vec_n = vocab >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  const int32_t tid = block_idx * int32_t(blockDim.x) + int32_t(threadIdx.x);
  const int32_t stride = num_blocks * int32_t(blockDim.x);
  for (int32_t i = tid; i < vec_n; i += stride) {
    const float4 v = row4[i];
    const int32_t base = i << 2;
    const unsigned long long k0 = kernels::score_id_order_key(v.x, base);
    const unsigned long long k1 = kernels::score_id_order_key(v.y, base + 1);
    const unsigned long long k2 = kernels::score_id_order_key(v.z, base + 2);
    const unsigned long long k3 = kernels::score_id_order_key(v.w, base + 3);
    if (k0 > best) best = k0;
    if (k1 > best) best = k1;
    if (k2 > best) best = k2;
    if (k3 > best) best = k3;
  }
  if (block_idx == 0) {
    const int32_t tail = (vec_n << 2) + int32_t(threadIdx.x);
    if (tail < vocab) {
      const unsigned long long kt = kernels::score_id_order_key(row[tail], tail);
      if (kt > best) best = kt;
    }
  }
  return block_max_key_256(best);
}

__launch_bounds__(256) __global__
    void greedy_decode_1_kernel(const float* __restrict__ logits, int32_t vocab,
                                const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                StepScratch* __restrict__ scratch,
                                const kernels::SamplingConfig* __restrict__ config,
                                int32_t do_mtp_transition) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  in     = kernels::pdl_coherent(in);
  const unsigned long long best =
      scan_row_argmax_key(logits, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[0], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[0], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[0], 0ull);
    scratch->argmax_done[0] = 0;
    const int32_t picked = kernels::id_from_order_key(win);
    out->licensed[0] = picked;
    out->licensed_count = 1;
    out->accepted = 0;
    out->anchor = picked;
    out->length = in->length + 1;
    if (config->token_counts != nullptr) atomicAdd(&config->token_counts[picked], 1);
    if (do_mtp_transition) {
      const int32_t p0 = in->positions[0];
      scratch->alignment_ids[0] = picked;
      scratch->bridge_pos = p0;
#pragma unroll
      for (int j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + 1 + j;
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_verify_accept_kernel(const float* __restrict__ logits, int32_t T, int32_t vocab,
                                     const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
                                     StepScratch* __restrict__ scratch,
                                     kernels::GdnStepControl* __restrict__ gdn_control,
                                     const kernels::SamplingConfig* __restrict__ config,
                                     int32_t do_mtp_transition) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  in     = kernels::pdl_coherent(in);
  const int32_t col = int32_t(blockIdx.y);
  const float* row = logits + std::size_t(col) * dims::kVocab;
  const unsigned long long best =
      scan_row_argmax_key(row, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[col], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[col], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[col], 0ull);
    scratch->argmax_done[col] = 0;
    out->target[col] = kernels::id_from_order_key(win);
    __threadfence();
    if (atomicAdd(&scratch->accept_done, 1) + 1 == T) {
      __threadfence();
      scratch->accept_done = 0;
      const int32_t k = T - 1;
      int32_t extent = in->k;
      if (extent < 0) extent = 0;
      if (extent > k) extent = k;
      int32_t a = 0;
      while (a < extent && __ldcg(&out->target[a]) == in->drafts[a]) ++a;
      const int32_t terminal = __ldcg(&out->target[a]);
      for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
      for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
      out->licensed[a] = terminal;
      const int32_t produced = a + 1;
      out->licensed_count = produced;
      out->accepted = a;
      out->anchor = terminal;
      out->length = in->length + produced;
      if (config->token_counts != nullptr) {
        for (int32_t i = 0; i < produced; ++i) atomicAdd(&config->token_counts[out->licensed[i]], 1);
      }
      gdn_control->commit = produced;
      if (do_mtp_transition) {
        const int32_t p0 = in->positions[0];
        for (int32_t j = 0; j < T; ++j) {
          scratch->alignment_ids[j] = j < a ? in->tokens[j + 1] : terminal;
        }
        scratch->bridge_pos = p0 + a;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
      }
    }
  }
}

__launch_bounds__(256) __global__
    void greedy_draft_advance_kernel(const float* __restrict__ logits, int32_t vocab,
                                     const int32_t* __restrict__ id_map,
                                     const float* __restrict__ src_hidden,
                                     float* __restrict__ dst_hidden, StepOutDev* __restrict__ out,
                                     StepScratch* __restrict__ scratch,
                                     kernels::DraftDistribution* __restrict__ dist, int32_t slot) {
  kernels::pdl_wait();
  kernels::pdl_trigger();
  logits = kernels::pdl_coherent(logits);
  if (src_hidden != nullptr && dst_hidden != nullptr) {
    src_hidden = kernels::pdl_coherent(src_hidden);
    constexpr int32_t kXVecs = dims::kStreamHidden / 4;
    const int32_t gid = int32_t(blockIdx.x) * int32_t(blockDim.x) + int32_t(threadIdx.x);
    const int32_t gstride = int32_t(gridDim.x) * int32_t(blockDim.x);
    const float4* s = reinterpret_cast<const float4*>(src_hidden);
    float4* d = reinterpret_cast<float4*>(dst_hidden);
    for (int32_t i = gid; i < kXVecs; i += gstride) d[i] = s[i];
  }
  const unsigned long long best =
      scan_row_argmax_key(logits, vocab, int32_t(blockIdx.x), int32_t(gridDim.x));
  if (threadIdx.x != 0) return;
  atomicMax(&scratch->argmax_key[0], best);
  __threadfence();
  if (atomicAdd(&scratch->argmax_done[0], 1) + 1 == int32_t(gridDim.x)) {
    const unsigned long long win = atomicExch(&scratch->argmax_key[0], 0ull);
    scratch->argmax_done[0] = 0;
    const int32_t row = kernels::id_from_order_key(win);
    const int32_t picked = id_map != nullptr ? id_map[row] : row;
    out->mtp_drafts[slot] = picked;
    scratch->ar_token[slot] = picked;
    if (dist != nullptr) dist->n = 0;
  }
}

__global__ void gather_rows_kernel(const uint8_t* src_codes, const __nv_bfloat16* src_scales,
                                   const int32_t* vocab, int32_t k, uint8_t* dst_codes,
                                   __nv_bfloat16* dst_scales) {
  const int32_t row = blockIdx.x;
  const int32_t src = vocab[row];
  const auto* s = reinterpret_cast<const uint4*>(src_codes + std::size_t(src) * k);
  auto* d = reinterpret_cast<uint4*>(dst_codes + std::size_t(row) * k);
  for (int i = threadIdx.x; i < k / 16; i += blockDim.x) d[i] = s[i];
  if (threadIdx.x == 0) dst_scales[row] = src_scales[src];
}

__global__ void ablate_delta_add_kernel(float* __restrict__ X, const float* __restrict__ delta,
                                        const float* __restrict__ dir1,
                                        const float* __restrict__ weight1_ptr,
                                        const float* __restrict__ dir2,
                                        const float* __restrict__ weight2_ptr) {
  const int idx = blockIdx.x;  // t * 4 + s
  const int tid = threadIdx.x;
  const float w1 = *weight1_ptr;
  const float w2 = (dir2 && weight2_ptr) ? *weight2_ptr : 0.0f;
  const std::size_t base = std::size_t(idx) * dims::kHidden;
  float* xrow = X + base;
  const float* drow = delta + base;
  if (w1 == 0.0f && w2 == 0.0f) {
    for (int d = tid; d < dims::kHidden; d += blockDim.x) xrow[d] += drow[d];
    return;
  }
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    const float v = drow[d];
    if (w1 != 0.0f) acc1 += dir1[d] * v;
    if (w2 != 0.0f) acc2 += dir2[d] * v;
  }
  __shared__ float smem1[256];
  __shared__ float smem2[256];
  smem1[tid] = acc1;
  smem2[tid] = acc2;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smem1[tid] += smem1[tid + stride];
      smem2[tid] += smem2[tid + stride];
    }
    __syncthreads();
  }
  const float s1 = w1 * smem1[0];
  const float s2 = w2 * smem2[0];
  for (int d = tid; d < dims::kHidden; d += blockDim.x) {
    float out = drow[d];
    if (w1 != 0.0f) out -= s1 * dir1[d];
    if (w2 != 0.0f) out -= s2 * dir2[d];
    xrow[d] += out;
  }
}

__global__ void log_softmax_topk_kernel(const float* __restrict__ logits, int32_t vocab, int32_t K,
                                        float* __restrict__ out_vals,
                                        int32_t* __restrict__ out_ids) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float local_max = -INFINITY;
  for (int i = tid; i < vocab; i += 256) local_max = fmaxf(local_max, x[i]);
  sval[tid] = local_max;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] = fmaxf(sval[tid], sval[tid + s]);
    __syncthreads();
  }
  const float rmax = sval[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);

  float prev_val = INFINITY;
  int32_t prev_id = -1;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int32_t bi = vocab;
    for (int i = tid; i < vocab; i += 256) {
      const float v = x[i];
      if ((v < prev_val || (v == prev_val && i > prev_id)) &&
          (v > bv || (v == bv && i < bi))) {
        bv = v;
        bi = i;
      }
    }
    sval[tid] = bv;
    sidx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        const float ov = sval[tid + s];
        const int32_t oi = sidx[tid + s];
        if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
          sval[tid] = ov;
          sidx[tid] = oi;
        }
      }
      __syncthreads();
    }
    prev_val = sval[0];
    prev_id = sidx[0];
    if (tid == 0) {
      out_vals[std::size_t(row) * K + k] = prev_val - lse;
      out_ids[std::size_t(row) * K + k] = prev_id;
    }
    __syncthreads();
  }
}

__global__ void log_softmax_gather_kernel(const float* __restrict__ logits, int32_t vocab,
                                          const int32_t* __restrict__ ref_ids, int32_t K,
                                          float* __restrict__ out_lp,
                                          int32_t* __restrict__ out_argmax) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* x = logits + std::size_t(row) * vocab;
  __shared__ float sval[256];
  __shared__ int32_t sidx[256];

  float bv = -INFINITY;
  int32_t bi = vocab;
  for (int i = tid; i < vocab; i += 256) {
    const float v = x[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  sval[tid] = bv;
  sidx[tid] = bi;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      const float ov = sval[tid + s];
      const int32_t oi = sidx[tid + s];
      if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
        sval[tid] = ov;
        sidx[tid] = oi;
      }
    }
    __syncthreads();
  }
  const float rmax = sval[0];
  if (tid == 0 && out_argmax != nullptr) out_argmax[row] = sidx[0];

  float local_sum = 0.0f;
  for (int i = tid; i < vocab; i += 256) local_sum += expf(x[i] - rmax);
  sval[tid] = local_sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) sval[tid] += sval[tid + s];
    __syncthreads();
  }
  const float lse = rmax + logf(sval[0]);
  const int32_t* ids = ref_ids + std::size_t(row) * K;
  float* dst = out_lp + std::size_t(row) * K;
  for (int k = tid; k < K; k += 256) dst[k] = x[ids[k]] - lse;
}

// ---------------------------------------------------------------------------------------------
// Shared warp-level Top-K merge + exact greedy / Leviathan speculative sampling helpers.

__device__ __forceinline__ unsigned long long topk_entry_key(kernels::LocalTopKEntry e) {
  if (e.token_id < 0 || e.token_id == INT_MAX || ::isnan(e.logit)) return 0ull;
  return kernels::sampling_sort_key(e.logit, e.token_id);
}

// Merges row `row` of local_topk (K entries) and optional peer_topk (K entries) into sorted
// cand_val[0..n_out), cand_idx[0..n_out) using all 32 warp lanes.
__device__ __forceinline__ int warp_merge_topk_row(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, std::int64_t row, int K,
    const kernels::SamplingConfig& cfg, int lane,
    float* cand_val, int* cand_idx) {
  const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(K);
  unsigned long long kl = (lane < K) ? topk_entry_key(local_topk[base + lane]) : 0ull;
  unsigned long long merged = kernels::sampling_warp_sort32_desc(kl, lane);
  if (peer_topk != nullptr) {
    const unsigned long long kp = (lane < K) ? topk_entry_key(peer_topk[base + lane]) : 0ull;
    const unsigned long long kp_sorted = kernels::sampling_warp_sort32_desc(kp, lane);
    merged = kernels::sampling_warp_merge_top20(merged, kp_sorted, lane);
  }
  if (lane < K) {
    if (merged != 0ull) {
      cand_val[lane] = kernels::sampling_key_float(merged);
      cand_idx[lane] = kernels::sampling_key_index(merged);
    } else {
      cand_val[lane] = -CUDART_INF_F;
      cand_idx[lane] = -1;
    }
  }
  __syncwarp();
  int n = K;
  if (cfg.top_k > 0 && cfg.top_k < n) n = cfg.top_k;
  while (n > 1 && cand_idx[n - 1] < 0) --n;
  return n;
}

__device__ __forceinline__ int plain_target_draw(const kernels::SamplingConfig& cfg, int pos,
                                                  const float* values, const int* ids,
                                                  int n, float* prob) {
  if (!(cfg.temperature > 0.0f) || n <= 1 || !::isfinite(values[0])) return ids[0];
  const int support = kernels::sampling_support(cfg, values, n, prob);
  const float u = kernels::sampling_uniform(cfg.seed, pos, kernels::kSamplePurposeDecode, 0u);
  return kernels::sampling_pick_from_support(ids, prob, support, -1, u);
}

// Single-warp kernel for TP=2 StepRunner decode/verify.
__launch_bounds__(32) __global__ void tp2_verify_accept_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t T, int32_t K,
    const StepInDev* __restrict__ in, StepOutDev* __restrict__ out,
    kernels::GdnStepControl* __restrict__ gdn_control,
    const kernels::SamplingConfig* __restrict__ config,
    const kernels::DraftDistribution* __restrict__ draft_dists, int32_t purpose_single) {
  const int lane = static_cast<int>(threadIdx.x);
  __shared__ float cand_val[kernels::kSamplerCandidateCap];
  __shared__ int cand_idx[kernels::kSamplerCandidateCap];
  __shared__ float prob[kernels::kSamplerCandidateCap];
  __shared__ int s_stop;

  const kernels::SamplingConfig cfg = config != nullptr ? *config : kernels::SamplingConfig{};
  const bool greedy = !(cfg.temperature > 0.0f);
  const int32_t k = T - 1;
  int32_t extent = in->k;
  if (extent < 0) extent = 0;
  if (extent > k) extent = k;

  if (lane == 0) {
    s_stop = 0;
    for (int32_t i = 0; i < T; ++i) out->licensed[i] = 0;
  }
  __syncwarp();

  if (T == 1) {
    const int n = warp_merge_topk_row(local_topk, peer_topk, 0, K, cfg, lane, cand_val,
                                      cand_idx);
    if (lane == 0) {
      int32_t picked = cand_idx[0];
      if (!greedy && n > 1 && ::isfinite(cand_val[0])) {
        const int support = kernels::sampling_support(cfg, cand_val, n, prob);
        const float u = kernels::sampling_uniform(cfg.seed, in->positions[0], purpose_single, 0u);
        picked = kernels::sampling_pick_from_support(cand_idx, prob, support, -1, u);
      }
      out->target[0] = cand_idx[0];
      out->licensed[0] = picked;
      out->licensed_count = 1;
      out->accepted = 0;
      out->anchor = picked;
      out->length = in->length + 1;
      if (cfg.token_counts != nullptr && picked >= 0 && picked < dims::kVocab) {
        atomicAdd(&cfg.token_counts[picked], 1);
      }
    }
    return;
  }

  int32_t accepted = 0;
  int32_t terminal = 0;
  const int32_t L = in->length;
  const bool use_dists = (draft_dists != nullptr && in->draft_kind != 0);

  for (int32_t col = 0; col < T; ++col) {
    const int n = warp_merge_topk_row(local_topk, peer_topk, col, K, cfg, lane,
                                      cand_val, cand_idx);
    if (lane == 0) {
      out->target[col] = cand_idx[0];
      if (!s_stop) {
        if (col < extent) {
          const int32_t d = in->drafts[col];
          if (greedy || cfg.replay_seed) {
            const int target = plain_target_draw(cfg, L + col, cand_val, cand_idx, n, prob);
            if (d == target) {
              out->licensed[col] = d;
              ++accepted;
            } else {
              terminal = target;
              s_stop = 1;
            }
          } else {
            const int support =
                (n > 1 && ::isfinite(cand_val[0])) ? kernels::sampling_support(cfg, cand_val, n, prob) : 1;
            if (support == 1) prob[0] = 1.0f;
            float p_d = 0.0f;
            for (int j = 0; j < support; ++j) {
              if (cand_idx[j] == d) {
                p_d = prob[j];
                break;
              }
            }
            float q_d = 1.0f;
            bool has_q = false;
            const kernels::DraftDistribution* dd = use_dists ? &draft_dists[col] : nullptr;
            if (dd != nullptr && dd->n > 0) {
              for (int j = 0; j < dd->n && j < kernels::kDraftSupport; ++j) {
                if (dd->ids[j] == d) {
                  q_d = dd->probs[j];
                  has_q = true;
                  break;
                }
              }
            }
            const float u =
                kernels::sampling_uniform(cfg.seed, L + col + 1, kernels::kSamplePurposeSpeculativeAccept, 0u);
            if (u * q_d < p_d) {
              out->licensed[col] = d;
              ++accepted;
            } else {
              const float u_corr = kernels::sampling_uniform(
                  cfg.seed, L + col + 1, kernels::kSamplePurposeSpeculativeCorrection, 0u);
              if (has_q) {
                terminal = kernels::sampling_pick_residual(cand_idx, prob, support, dd->ids,
                                                           dd->probs, dd->n, u_corr);
              } else {
                terminal = kernels::sampling_pick_from_support(cand_idx, prob, support, d, u_corr);
              }
              s_stop = 1;
            }
          }
        } else {
          // All `extent` drafts accepted: emit bonus token from column `extent`.
          if (cfg.replay_seed || greedy || n <= 1 || !::isfinite(cand_val[0])) {
            terminal = plain_target_draw(cfg, L + col, cand_val, cand_idx, n, prob);
          } else {
            const int support = kernels::sampling_support(cfg, cand_val, n, prob);
            const float u_bonus = kernels::sampling_uniform(
                cfg.seed, L + extent + 1, kernels::kSamplePurposeSpeculativeBonus, 0u);
            terminal = kernels::sampling_pick_from_support(cand_idx, prob, support, -1, u_bonus);
          }
          s_stop = 1;
        }
      }
    }
    __syncwarp();
    if (s_stop) break;
  }

  if (lane == 0) {
    out->licensed[accepted] = terminal;
    const int32_t produced = accepted + 1;
    out->licensed_count = produced;
    out->accepted = accepted;
    out->anchor = terminal;
    out->length = L + produced;
    if (gdn_control != nullptr) gdn_control->commit = produced;
    if (cfg.token_counts != nullptr) {
      for (int32_t i = 0; i < produced; ++i) {
        const int32_t tok = out->licensed[i];
        if (tok >= 0 && tok < dims::kVocab) atomicAdd(&cfg.token_counts[tok], 1);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Batched multi-sequence step glue kernels.

__global__ void batch_prep_kernel(const BatchStepInDev* __restrict__ in, int32_t B,
                                  int32_t T_per_seq, int32_t* __restrict__ slot_token_counts,
                                  const int32_t* __restrict__ state_block_tables,
                                  int32_t max_pages_per_seq,
                                  kernels::SamplingConfig* __restrict__ seq_cfgs_out,
                                  kernels::SamplingConfig* __restrict__ row_cfgs_out,
                                  int32_t* __restrict__ batch_block_tables_out) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t slot = in->active_slots[b];

  if (tid == 0) {
    kernels::SamplingConfig cfg = in->cfgs[b];
    const bool use_penalties =
        (cfg.repetition_penalty != 1.0f || cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
    cfg.token_counts =
        (slot >= 0 && use_penalties && slot_token_counts != nullptr)
            ? (slot_token_counts + static_cast<std::size_t>(slot) * dims::kVocab)
            : nullptr;
    seq_cfgs_out[b] = cfg;
    for (int32_t j = 0; j < T_per_seq; ++j) {
      row_cfgs_out[static_cast<std::size_t>(b) * T_per_seq + j] = cfg;
    }
  }

  if (slot < 0 || state_block_tables == nullptr || batch_block_tables_out == nullptr) return;
  const int32_t p0 = in->pos0[b];
  if (p0 < 0) return;
  int32_t pages = (p0 + T_per_seq + 63) / 64;
  if (pages > max_pages_per_seq) pages = max_pages_per_seq;
  const int32_t* src =
      state_block_tables + static_cast<std::size_t>(slot) * static_cast<std::size_t>(max_pages_per_seq);
  int32_t* dst =
      batch_block_tables_out + static_cast<std::size_t>(b) * static_cast<std::size_t>(max_pages_per_seq);
  for (int i = tid; i < pages; i += static_cast<int>(blockDim.x)) {
    dst[i] = src[i];
  }
}

__launch_bounds__(32) __global__ void batched_verify_accept_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t B, int32_t T_per_seq, int32_t K,
    const BatchStepInDev* __restrict__ in, const kernels::SamplingConfig* __restrict__ seq_cfgs,
    BatchStepOutDev* __restrict__ out,
    const kernels::DraftDistribution* __restrict__ slot_draft_dists,
    int32_t* __restrict__ ple_history_dev, int32_t eos_token) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int lane = static_cast<int>(threadIdx.x);

  const int32_t slot = in->active_slots[b];
  if (slot < 0) {
    if (lane == 0) {
      out->licensed_count[b] = 0;
      out->accepted[b] = 0;
      out->anchor[b] = -1;
      for (int32_t i = 0; i < T_per_seq; ++i) {
        out->licensed[static_cast<std::size_t>(b) * T_per_seq + i] = 0;
      }
    }
    return;
  }

  __shared__ float cand_val[kernels::kSamplerCandidateCap];
  __shared__ int cand_idx[kernels::kSamplerCandidateCap];
  __shared__ float prob[kernels::kSamplerCandidateCap];
  __shared__ int s_stop;

  const kernels::SamplingConfig cfg = seq_cfgs[b];
  const bool greedy = !(cfg.temperature > 0.0f);
  const int32_t p0 = in->pos0[b];
  const int32_t row_base = b * T_per_seq;
  const int32_t* seq_drafts = in->drafts + row_base;
  int32_t* seq_licensed = out->licensed + row_base;
  const int32_t k = T_per_seq - 1;
  int32_t extent = in->draft_counts[b];
  if (extent < 0) extent = 0;
  if (extent > k) extent = k;

  if (lane == 0) {
    s_stop = 0;
    for (int32_t i = 0; i < T_per_seq; ++i) seq_licensed[i] = 0;
  }
  __syncwarp();

  int32_t accepted = 0;
  int32_t terminal = 0;

  if (in->forced_tokens[b] >= 0) {
    terminal = in->forced_tokens[b];
  } else if (T_per_seq == 1 || extent == 0) {
    const int n = warp_merge_topk_row(local_topk, peer_topk, row_base, K, cfg, lane,
                                      cand_val, cand_idx);
    if (lane == 0) {
      if (greedy || n <= 1 || !::isfinite(cand_val[0])) {
        terminal = cand_idx[0];
      } else {
        const int support = kernels::sampling_support(cfg, cand_val, n, prob);
        const float u =
            kernels::sampling_uniform(cfg.seed, p0, kernels::kSamplePurposeDecode, 0u);
        terminal = kernels::sampling_pick_from_support(cand_idx, prob, support, -1, u);
      }
    }
  } else {
    int32_t forced_cnt = in->forced_count[b];
    if (forced_cnt < 0) forced_cnt = 0;
    if (forced_cnt > extent) forced_cnt = extent;
    const bool use_dists = (slot_draft_dists != nullptr && in->draft_kind[b] != 0);
    const kernels::DraftDistribution* dd_base =
        use_dists ? (slot_draft_dists + static_cast<std::size_t>(slot) * kStepMaxTokens) : nullptr;
    for (int32_t col = 0; col <= extent; ++col) {
      if (col < forced_cnt) {
        if (lane == 0) {
          seq_licensed[col] = seq_drafts[col];
          ++accepted;
        }
        __syncwarp();
        continue;
      }
      const int n = warp_merge_topk_row(local_topk, peer_topk, row_base + col, K, cfg,
                                        lane, cand_val, cand_idx);
      if (lane == 0 && !s_stop) {
        if (col < extent) {
          const int32_t d = seq_drafts[col];
          if (greedy || cfg.replay_seed) {
            const int target = plain_target_draw(cfg, p0 + col, cand_val, cand_idx, n, prob);
            if (d == target) {
              seq_licensed[col] = d;
              ++accepted;
            } else {
              terminal = target;
              s_stop = 1;
            }
          } else {
            const int support =
                (n > 1 && ::isfinite(cand_val[0])) ? kernels::sampling_support(cfg, cand_val, n, prob) : 1;
            if (support == 1) prob[0] = 1.0f;
            float p_d = 0.0f;
            for (int j = 0; j < support; ++j) {
              if (cand_idx[j] == d) {
                p_d = prob[j];
                break;
              }
            }
            float q_d = 1.0f;
            bool has_q = false;
            const kernels::DraftDistribution* dd = dd_base ? &dd_base[col] : nullptr;
            if (dd != nullptr && dd->n > 0) {
              for (int j = 0; j < dd->n && j < kernels::kDraftSupport; ++j) {
                if (dd->ids[j] == d) {
                  q_d = dd->probs[j];
                  has_q = true;
                  break;
                }
              }
            }
            const float u = kernels::sampling_uniform(
                cfg.seed, p0 + col + 1, kernels::kSamplePurposeSpeculativeAccept, 0u);
            if (u * q_d < p_d) {
              seq_licensed[col] = d;
              ++accepted;
            } else {
              const float u_corr = kernels::sampling_uniform(
                  cfg.seed, p0 + col + 1, kernels::kSamplePurposeSpeculativeCorrection, 0u);
              if (has_q) {
                terminal = kernels::sampling_pick_residual(cand_idx, prob, support, dd->ids,
                                                           dd->probs, dd->n, u_corr);
              } else {
                terminal = kernels::sampling_pick_from_support(cand_idx, prob, support, d, u_corr);
              }
              s_stop = 1;
            }
          }
        } else {
          if (cfg.replay_seed || greedy || n <= 1 || !::isfinite(cand_val[0])) {
            terminal = plain_target_draw(cfg, p0 + col, cand_val, cand_idx, n, prob);
          } else {
            const int support = kernels::sampling_support(cfg, cand_val, n, prob);
            const float u_bonus = kernels::sampling_uniform(
                cfg.seed, p0 + extent + 1, kernels::kSamplePurposeSpeculativeBonus, 0u);
            terminal = kernels::sampling_pick_from_support(cand_idx, prob, support, -1, u_bonus);
          }
          s_stop = 1;
        }
      }
      __syncwarp();
      if (s_stop) break;
    }
  }

  if (lane == 0) {
    seq_licensed[accepted] = terminal;
    const int32_t produced = accepted + 1;
    out->licensed_count[b] = produced;
    out->accepted[b] = accepted;
    out->anchor[b] = terminal;
    if (cfg.token_counts != nullptr) {
      for (int32_t i = 0; i < produced; ++i) {
        const int32_t tok = seq_licensed[i];
        if (tok >= 0 && tok < dims::kVocab) atomicAdd(&cfg.token_counts[tok], 1);
      }
    }
    // Advance device PLE n-gram history by the `produced` committed input tokens:
    // tokens[row_base + 0] (anchor) and tokens[row_base + 1..accepted] (accepted drafts).
    if (ple_history_dev != nullptr) {
      int32_t prev1 = ple_history_dev[slot * 2 + 0];
      int32_t prev2 = ple_history_dev[slot * 2 + 1];
      for (int32_t i = 0; i < produced; ++i) {
        const int32_t tok = in->tokens[row_base + i];
        prev2 = prev1;
        prev1 = (tok == eos_token) ? eos_token : tok;
      }
      ple_history_dev[slot * 2 + 0] = prev1;
      ple_history_dev[slot * 2 + 1] = prev2;
    }
  }
}

__global__ void scatter_slot_drafts_kernel(int32_t B, const int32_t* __restrict__ active_slots,
                                           const int32_t* __restrict__ enable_dflash,
                                           const kernels::DraftDistribution* __restrict__ batch_dists,
                                           kernels::DraftDistribution* __restrict__ slot_dists,
                                           BatchStepOutDev* out_conf) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int32_t slot = active_slots[b];
  if (slot < 0) return;
  const int s = static_cast<int>(threadIdx.x);
  if (s >= kernels::kDflashDraftSlots) return;
  kernels::DraftDistribution* dst =
      slot_dists + static_cast<std::size_t>(slot) * kStepMaxTokens + s;
  const std::size_t idx = static_cast<std::size_t>(b) * kernels::kDflashDraftSlots + s;
  if (enable_dflash != nullptr && enable_dflash[b] == 0) {
    dst->n = 0;
    if (out_conf != nullptr) {
      out_conf->draft_conf[idx] = 1.0f;
      out_conf->draft_conf_expected[idx] = 1.0f;
    }
  } else {
    const kernels::DraftDistribution& d = batch_dists[idx];
    *dst = d;
    if (out_conf != nullptr) {
      const int32_t token = out_conf->next_drafts[idx];
      float conf = d.n > 0 ? 0.0f : 1.0f;
      float expected = d.n > 0 ? 0.0f : 1.0f;
      for (int i = 0; i < d.n && i < kernels::kDraftSupport; ++i) {
        if (d.ids[i] == token) conf = d.probs[i];
        expected += d.probs[i] * d.probs[i];
      }
      out_conf->draft_conf[idx] = conf;
      out_conf->draft_conf_expected[idx] = expected;
    }
  }
}

__global__ void scatter_slot_drafts_raw_kernel(
    int32_t B, const int32_t* __restrict__ active_slots, const int32_t* __restrict__ enable_dflash,
    const kernels::DraftDistribution* __restrict__ batch_dists,
    const int32_t* __restrict__ batch_drafts, kernels::DraftDistribution* __restrict__ slot_dists,
    float* __restrict__ conf_out, float* __restrict__ expected_out) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int32_t slot = active_slots[b];
  if (slot < 0) return;
  const int s = static_cast<int>(threadIdx.x);
  if (s >= kernels::kDflashDraftSlots) return;
  kernels::DraftDistribution* dst =
      slot_dists + static_cast<std::size_t>(slot) * kStepMaxTokens + s;
  const std::size_t idx = static_cast<std::size_t>(b) * kernels::kDflashDraftSlots + s;
  if (enable_dflash != nullptr && enable_dflash[b] == 0) {
    dst->n = 0;
    if (conf_out != nullptr) conf_out[idx] = 1.0f;
    if (expected_out != nullptr) expected_out[idx] = 1.0f;
  } else {
    const kernels::DraftDistribution& d = batch_dists[idx];
    *dst = d;
    if (conf_out != nullptr || expected_out != nullptr) {
      const int32_t token = batch_drafts[idx];
      float conf          = d.n > 0 ? 0.0f : 1.0f;
      float expected      = d.n > 0 ? 0.0f : 1.0f;
      for (int i = 0; i < d.n && i < kernels::kDraftSupport; ++i) {
        if (d.ids[i] == token) conf = d.probs[i];
        expected += d.probs[i] * d.probs[i];
      }
      if (conf_out != nullptr) conf_out[idx] = conf;
      if (expected_out != nullptr) expected_out[idx] = expected;
    }
  }
}

__global__ void draft_confidence_raw_kernel(const kernels::DraftDistribution* dists,
                                            const int32_t* drafts, float* conf_out,
                                            float* expected_out, int32_t slots) {
  const int j = static_cast<int>(threadIdx.x);
  if (j >= slots) return;
  const kernels::DraftDistribution& d = dists[j];
  const int32_t token = drafts[j];
  float conf = d.n > 0 ? 0.0f : 1.0f;
  float expected = d.n > 0 ? 0.0f : 1.0f;
  for (int i = 0; i < d.n && i < kernels::kDraftSupport; ++i) {
    if (d.ids[i] == token) conf = d.probs[i];
    expected += d.probs[i] * d.probs[i];
  }
  conf_out[j] = conf;
  expected_out[j] = expected;
}

__global__ void copy_batch_in_kernel(BatchStepInDev* __restrict__ dst,
                                     const BatchStepInDev* __restrict__ src, int32_t B,
                                     int32_t T_per_seq) {
  const int tid = static_cast<int>(threadIdx.x);
  const int M   = B * T_per_seq;
  for (int i = tid; i < M; i += static_cast<int>(blockDim.x)) {
    dst->tokens[i]       = src->tokens[i];
    dst->positions[i]    = src->positions[i];
    dst->drafts[i]       = src->drafts[i];
    dst->mask_row_idx[i] = src->mask_row_idx[i];
  }
  if (tid < B) {
    dst->active_slots[tid]  = src->active_slots[tid];
    dst->pos0[tid]          = src->pos0[tid];
    dst->forced_tokens[tid] = src->forced_tokens[tid];
    dst->forced_count[tid]  = src->forced_count[tid];
    dst->draft_counts[tid]  = src->draft_counts[tid];
    dst->draft_kind[tid]    = src->draft_kind[tid];
    dst->enable_dflash[tid] = src->enable_dflash[tid];
    dst->seq_steps[tid]     = src->seq_steps[tid];
    dst->rope_deltas[tid]   = src->rope_deltas[tid];
  }
  if (tid == 0) {
    dst->loop_cd_omega = src->loop_cd_omega;
  }
  static_assert(sizeof(kernels::SamplingConfig) % 8 == 0, "SamplingConfig must be 8B aligned");
  const int cfg_words = B * static_cast<int>(sizeof(kernels::SamplingConfig) / 8);
  const auto* s_cfg   = reinterpret_cast<const uint64_t*>(src->cfgs);
  auto* d_cfg         = reinterpret_cast<uint64_t*>(dst->cfgs);
  for (int i = tid; i < cfg_words; i += static_cast<int>(blockDim.x)) {
    d_cfg[i] = s_cfg[i];
  }
  const int n_supp = min(max(src->supp_count, 0), kernels::kDflashMaxSupplement);
  if (tid == 0) dst->supp_count = n_supp;
  for (int i = tid; i < n_supp; i += static_cast<int>(blockDim.x)) {
    dst->supp_ids[i] = src->supp_ids[i];
  }
}

__global__ void copy_batch_out_kernel(BatchStepOutDev* __restrict__ dst,
                                      const BatchStepOutDev* __restrict__ src, int32_t B,
                                      int32_t T_per_seq, int32_t copy_drafts) {
  const int tid = static_cast<int>(threadIdx.x);
  const int M   = B * T_per_seq;
  for (int i = tid; i < M; i += static_cast<int>(blockDim.x)) {
    dst->licensed[i] = src->licensed[i];
  }
  if (tid < B) {
    dst->licensed_count[tid] = src->licensed_count[tid];
    dst->accepted[tid]       = src->accepted[tid];
    dst->anchor[tid]         = src->anchor[tid];
  }
  if (copy_drafts != 0) {
    const int nd = B * kernels::kDflashDraftSlots;
    for (int i = tid; i < nd; i += static_cast<int>(blockDim.x)) {
      dst->next_drafts[i]         = src->next_drafts[i];
      dst->draft_conf[i]          = src->draft_conf[i];
      dst->draft_conf_expected[i] = src->draft_conf_expected[i];
    }
  }
}

__global__ void copy_batch_draft_out_kernel(BatchStepOutDev* __restrict__ dst,
                                            const BatchStepOutDev* __restrict__ src, int32_t B) {
  const int tid = static_cast<int>(threadIdx.x);
  const int nd  = B * kernels::kDflashDraftSlots;
  for (int i = tid; i < nd; i += static_cast<int>(blockDim.x)) {
    dst->next_drafts[i]         = src->next_drafts[i];
    dst->draft_conf[i]          = src->draft_conf[i];
    dst->draft_conf_expected[i] = src->draft_conf_expected[i];
  }
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src, PackedRowGatherTable table,
                                       int32_t cols, float* __restrict__ dst) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= table.num_rows) return;
  const int src_row = table.row_indices[r];
  const int vecs    = cols >> 2;
  const auto* s =
      reinterpret_cast<const float4*>(src + static_cast<std::size_t>(src_row) * cols);
  auto* d = reinterpret_cast<float4*>(dst + static_cast<std::size_t>(r) * cols);
  for (int i = static_cast<int>(threadIdx.x); i < vecs; i += static_cast<int>(blockDim.x)) {
    d[i] = s[i];
  }
}

__global__ void scatter_ple_history_kernel(int32_t* __restrict__ ple_history_pool,
                                           PackedPleHistoryTable table) {
  const int i = static_cast<int>(threadIdx.x);
  if (i >= table.num_items) return;
  const auto& item                           = table.items[i];
  ple_history_pool[item.active_slot * 2]     = item.prev1;
  ple_history_pool[item.active_slot * 2 + 1] = item.prev2;
}

}  // namespace

void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s) {
  if (bytes % 16 != 0) throw std::invalid_argument("step_copy: size must be a multiple of 16");
  const int threads = bytes >= 4096 ? 256 : 32;
  copy16_kernel<<<1, threads, 0, s>>>(static_cast<int4*>(dst), static_cast<const int4*>(src),
                                      int(bytes / 16));
  CUDA_CHECK(cudaGetLastError());
}

void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s) {
  finish_single_kernel<<<1, 32, 0, s>>>(in, out);
  CUDA_CHECK(cudaGetLastError());
}

void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s) {
  logit_gaps_kernel<<<rows, 256, 0, s>>>(logits, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void draft_confidence_kernel(const kernels::DraftDistribution* dists, StepOutDev* out,
                                        int32_t slots) {
  const int j = threadIdx.x;
  if (j >= slots) return;
  const kernels::DraftDistribution& d = dists[j];
  const int32_t token = out->mtp_drafts[j];
  float conf = d.n > 0 ? 0.0f : 1.0f;
  float expected = d.n > 0 ? 0.0f : 1.0f;
  for (int i = 0; i < d.n && i < kernels::kDraftSupport; ++i) {
    if (d.ids[i] == token) conf = d.probs[i];
    expected += d.probs[i] * d.probs[i];
  }
  out->draft_conf[j] = conf;
  out->draft_conf_expected[j] = expected;
}

void step_draft_confidence(const kernels::DraftDistribution* dists, StepOutDev* out, int32_t slots,
                           cudaStream_t s) {
  draft_confidence_kernel<<<1, 32, 0, s>>>(dists, out, slots);
  CUDA_CHECK(cudaGetLastError());
}

void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s) {
  set_commit_kernel<<<1, 32, 0, s>>>(out, control);
  CUDA_CHECK(cudaGetLastError());
}

void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s) {
  mtp_transition_kernel<<<1, 32, 0, s>>>(in, out, T, scratch);
  CUDA_CHECK(cudaGetLastError());
}

void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s) {
  select_hidden_kernel<<<dims::kStreamHidden / (4 * 256), 256, 0, s>>>(src, out, dst);
  CUDA_CHECK(cudaGetLastError());
}

void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s) {
  // 2048 + 512 + 1024 + 64 + 1 = 3649 threads -> 15 CTAs of 256.
  CUDA_CHECK(kernels::pdl_launch(select_mtp_qsa_kernel, dim3(15), dim3(256), 0, s, q, qkv, q_idx,
                                 inj, x_mtp, out, x_ar));
  CUDA_CHECK(cudaGetLastError());
}

void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s) {
  const int blocks = (dst != nullptr && src != nullptr) ? dims::kStreamHidden / (4 * 256) : 1;
  const int threads = (dst != nullptr && src != nullptr) ? 256 : 32;
  ar_advance_kernel<<<blocks, threads, 0, s>>>(src, dst, out, scratch, slot);
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s) {
  CUDA_CHECK(kernels::pdl_launch(greedy_decode_1_kernel, dim3(64), dim3(256), 0, s, logits, vocab,
                                 in, out, scratch, config, do_mtp_transition ? 1 : 0));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s) {
  const dim3 grid(32, static_cast<unsigned int>(T));
  CUDA_CHECK(kernels::pdl_launch(greedy_verify_accept_kernel, grid, dim3(256), 0, s, logits, T,
                                 vocab, in, out, scratch, gdn_control, config,
                                 do_mtp_transition ? 1 : 0));
  CUDA_CHECK(cudaGetLastError());
}

void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s) {
  const int blocks = vocab > 65536 ? 64 : 16;
  CUDA_CHECK(kernels::pdl_launch(greedy_draft_advance_kernel, dim3(blocks), dim3(256), 0, s, logits,
                                 vocab, id_map, src_hidden, dst_hidden, out, scratch, dist, slot));
  CUDA_CHECK(cudaGetLastError());
}

void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s) {
  if (k % 16 != 0) throw std::invalid_argument("gather_fp8_rows: k must be a multiple of 16");
  gather_rows_kernel<<<rows, 128, 0, s>>>(src_codes, src_scales, vocab, k, dst_codes, dst_scales);
  CUDA_CHECK(cudaGetLastError());
}

void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2, const float* weight2) {
  ablate_delta_add_kernel<<<T * dims::kStreams, 256, 0, s>>>(X, delta, dir, weight, dir2, weight2);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s) {
  log_softmax_topk_kernel<<<rows, 256, 0, s>>>(logits, vocab, K, out_vals, out_ids);
  CUDA_CHECK(cudaGetLastError());
}

void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s) {
  log_softmax_gather_kernel<<<rows, 256, 0, s>>>(logits, vocab, ref_ids, K, out_logprobs,
                                                 out_argmax);
  CUDA_CHECK(cudaGetLastError());
}

void step_tp2_verify_accept(const kernels::LocalTopKEntry* local_topk,
                            const kernels::LocalTopKEntry* peer_topk, int32_t T, int32_t K,
                            const StepInDev* in, StepOutDev* out,
                            kernels::GdnStepControl* gdn_control,
                            const kernels::SamplingConfig* config,
                            const kernels::DraftDistribution* draft_dists, int32_t purpose_single,
                            cudaStream_t s) {
  if (T <= 0) return;
  tp2_verify_accept_kernel<<<1, 32, 0, s>>>(local_topk, peer_topk, T, K, in, out, gdn_control,
                                            config, draft_dists, purpose_single);
  CUDA_CHECK(cudaGetLastError());
}

void step_batch_prep(const BatchStepInDev* in, int32_t B, int32_t T_per_seq,
                     int32_t* slot_token_counts, const int32_t* state_block_tables,
                     int32_t max_pages_per_seq, kernels::SamplingConfig* seq_cfgs_out,
                     kernels::SamplingConfig* row_cfgs_out, int32_t* batch_block_tables_out,
                     cudaStream_t s) {
  if (B <= 0) return;
  batch_prep_kernel<<<static_cast<unsigned>(B), 256, 0, s>>>(
      in, B, T_per_seq, slot_token_counts, state_block_tables, max_pages_per_seq, seq_cfgs_out,
      row_cfgs_out, batch_block_tables_out);
  CUDA_CHECK(cudaGetLastError());
}

void step_batched_verify_accept(const kernels::LocalTopKEntry* local_topk,
                                const kernels::LocalTopKEntry* peer_topk, int32_t B,
                                int32_t T_per_seq, int32_t K, const BatchStepInDev* in,
                                const kernels::SamplingConfig* seq_cfgs, BatchStepOutDev* out,
                                const kernels::DraftDistribution* slot_draft_dists,
                                int32_t* ple_history_dev, int32_t eos_token, cudaStream_t s) {
  if (B <= 0) return;
  batched_verify_accept_kernel<<<static_cast<unsigned>(B), 32, 0, s>>>(
      local_topk, peer_topk, B, T_per_seq, K, in, seq_cfgs, out, slot_draft_dists, ple_history_dev,
      eos_token);
  CUDA_CHECK(cudaGetLastError());
}

void step_scatter_slot_drafts(int32_t B, const int32_t* active_slots, const int32_t* enable_dflash,
                              const kernels::DraftDistribution* batch_dists,
                              kernels::DraftDistribution* slot_dists, cudaStream_t s,
                              BatchStepOutDev* out_conf) {
  if (B <= 0) return;
  scatter_slot_drafts_kernel<<<static_cast<unsigned>(B), 32, 0, s>>>(
      B, active_slots, enable_dflash, batch_dists, slot_dists, out_conf);
  CUDA_CHECK(cudaGetLastError());
}

void step_scatter_slot_drafts_raw(int32_t B, const int32_t* active_slots,
                                  const int32_t* enable_dflash,
                                  const kernels::DraftDistribution* batch_dists,
                                  const int32_t* batch_drafts,
                                  kernels::DraftDistribution* slot_dists, float* conf_out,
                                  float* expected_out, cudaStream_t s) {
  if (B <= 0) return;
  scatter_slot_drafts_raw_kernel<<<static_cast<unsigned>(B), 32, 0, s>>>(
      B, active_slots, enable_dflash, batch_dists, batch_drafts, slot_dists, conf_out,
      expected_out);
  CUDA_CHECK(cudaGetLastError());
}

void step_draft_confidence_raw(const kernels::DraftDistribution* dists, const int32_t* drafts,
                               float* conf_out, float* expected_out, int32_t slots,
                               cudaStream_t s) {
  if (slots <= 0) return;
  draft_confidence_raw_kernel<<<1, 32, 0, s>>>(dists, drafts, conf_out, expected_out, slots);
  CUDA_CHECK(cudaGetLastError());
}

void step_copy_batch_in(BatchStepInDev* dst, const BatchStepInDev* src, int32_t B,
                        int32_t T_per_seq, cudaStream_t s) {
  if (B <= 0 || T_per_seq <= 0) return;
  copy_batch_in_kernel<<<1, 256, 0, s>>>(dst, src, B, T_per_seq);
  CUDA_CHECK(cudaGetLastError());
}

void step_copy_batch_out(BatchStepOutDev* dst, const BatchStepOutDev* src, int32_t B,
                         int32_t T_per_seq, bool copy_drafts, cudaStream_t s) {
  if (B <= 0 || T_per_seq <= 0) return;
  copy_batch_out_kernel<<<1, 128, 0, s>>>(dst, src, B, T_per_seq, copy_drafts ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

void step_copy_batch_draft_out(BatchStepOutDev* dst, const BatchStepOutDev* src, int32_t B,
                               cudaStream_t s) {
  if (B <= 0) return;
  copy_batch_draft_out_kernel<<<1, 128, 0, s>>>(dst, src, B);
  CUDA_CHECK(cudaGetLastError());
}

void step_gather_rows_f32(const float* src, const PackedRowGatherTable& table, int32_t cols,
                          float* dst, cudaStream_t s) {
  if (table.num_rows <= 0 || cols <= 0) return;
  if ((cols & 3) != 0) throw std::invalid_argument("step_gather_rows_f32: cols must be multiple of 4");
  gather_rows_f32_kernel<<<static_cast<unsigned>(table.num_rows), 256, 0, s>>>(src, table, cols, dst);
  CUDA_CHECK(cudaGetLastError());
}

void step_scatter_ple_history(int32_t* ple_history_pool, const PackedPleHistoryTable& table,
                              cudaStream_t s) {
  if (table.num_items <= 0) return;
  scatter_ple_history_kernel<<<1, 32, 0, s>>>(ple_history_pool, table);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void tree_prep_kernel(const TreeStepInDev* __restrict__ in,
                                 int32_t* __restrict__ slot_token_counts,
                                 const int32_t* __restrict__ state_block_tables,
                                 int32_t max_pages_per_seq,
                                 kernels::SamplingConfig* __restrict__ seq_cfg_out,
                                 int32_t* __restrict__ block_table_out) {
  const int tid  = static_cast<int>(threadIdx.x);
  const int slot = in->tree.active_slot;
  if (tid == 0) {
    kernels::SamplingConfig cfg = in->cfg;
    const bool pen = (cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f);
    cfg.token_counts =
        (slot >= 0 && pen && slot_token_counts != nullptr)
            ? (slot_token_counts + static_cast<std::size_t>(slot) * dims::kVocab)
            : nullptr;
    *seq_cfg_out = cfg;
  }
  if (block_table_out != nullptr && state_block_tables != nullptr && max_pages_per_seq > 0) {
    const int32_t* src = (slot >= 0) ? (state_block_tables + static_cast<std::size_t>(slot) *
                                                                 max_pages_per_seq)
                                     : nullptr;
    for (int i = tid; i < max_pages_per_seq; i += static_cast<int>(blockDim.x)) {
      block_table_out[i] = src != nullptr ? src[i] : 0;
    }
  }
}

__launch_bounds__(32) __global__ void tree_verify_accept_kernel(
    const kernels::LocalTopKEntry* __restrict__ local_topk,
    const kernels::LocalTopKEntry* __restrict__ peer_topk, int32_t K,
    const TreeStepInDev* __restrict__ in, const kernels::SamplingConfig* __restrict__ seq_cfg,
    TreeStepOutDev* __restrict__ out, const kernels::DraftDistribution* __restrict__ slot_tree_dists,
    int32_t* __restrict__ ple_history_dev, int32_t eos_token) {
  const int lane = static_cast<int>(threadIdx.x);
  __shared__ float cand_val[kernels::kSamplerCandidateCap];
  __shared__ int cand_idx[kernels::kSamplerCandidateCap];
  __shared__ float p_cur[kernels::kSamplerCandidateCap];
  __shared__ int s_cur;
  __shared__ int s_stop;

  const int slot   = in->tree.active_slot;
  const int32_t p0 = in->tree.pos0;
  if (slot < 0 || p0 < 0) {
    if (lane == 0) {
      out->licensed_count     = 0;
      out->accepted           = 0;
      out->anchor             = -1;
      out->commit.count       = 0;
      out->commit.active_slot = -1;
      out->commit.pos0        = -1;
    }
    return;
  }

  const kernels::SamplingConfig cfg = seq_cfg != nullptr ? *seq_cfg : in->cfg;
  const bool greedy                 = !(cfg.temperature > 0.0f);
  const kernels::DraftDistribution* node_dists =
      slot_tree_dists != nullptr
          ? (slot_tree_dists + static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes)
          : nullptr;

  if (lane == 0) {
    s_cur                  = 0;
    s_stop                 = 0;
    out->commit.active_slot = slot;
    out->commit.pos0        = p0;
    out->commit.path[0]     = 0;
    for (int i = 0; i < kernels::kSpecTreeMaxDepth; ++i) out->licensed[i] = 0;
  }
  __syncwarp();

  int32_t accepted = 0;
  int32_t terminal = 0;

  if (in->forced_token >= 0) {
    terminal = in->forced_token;
  } else {
    for (int depth = 0; depth < kernels::kSpecTreeMaxDepth; ++depth) {
      const int cur = s_cur;
      const int n   = warp_merge_topk_row(local_topk, peer_topk, cur, K, cfg, lane, cand_val,
                                          cand_idx);
      if (lane == 0) {
        const int r = in->tree.num_children[cur];
        if (r <= 0 || depth == kernels::kSpecTreeMaxDepth - 1) {
          // Leaf node: emit bonus/decode token.
          if (greedy || n <= 1 || !::isfinite(cand_val[0])) {
            terminal = cand_idx[0];
          } else {
            const int S = kernels::sampling_support(cfg, cand_val, n, p_cur);
            const float u_bonus = kernels::sampling_uniform(
                cfg.seed, p0 + depth + 1, kernels::kSamplePurposeSpeculativeBonus, 0u);
            terminal = kernels::sampling_pick_from_support(cand_idx, p_cur, S, -1, u_bonus);
          }
          s_stop = 1;
        } else if (greedy) {
          const int32_t arg = cand_idx[0];
          int hit_ch        = -1;
          for (int m = 0; m < r; ++m) {
            const int ch = in->tree.children[cur][m];
            if (in->tree.tokens[ch] == arg) {
              hit_ch = ch;
              break;
            }
          }
          if (hit_ch >= 0) {
            out->licensed[depth]      = arg;
            ++accepted;
            out->commit.path[depth + 1] = hit_ch;
            s_cur                     = hit_ch;
          } else {
            terminal = arg;
            s_stop   = 1;
          }
        } else {
          // 100% lossless exact without-replacement SpecInfer / Sequoia verification.
          const int S = (n > 1 && ::isfinite(cand_val[0]))
                            ? kernels::sampling_support(cfg, cand_val, n, p_cur)
                            : 1;
          if (S == 1) p_cur[0] = 1.0f;

          // Copy node cur's base DraftDistribution for without-replacement updates.
          const int ds = static_cast<int>(in->tree.dist_slot[cur]);
          kernels::DraftDistribution q_rem{};
          float q_rem_mass = 0.0f;
          if (node_dists != nullptr && ds >= 0 && ds < kernels::kSpecTreeMaxNodes) {
            q_rem = node_dists[ds];
            for (int k = 0; k < q_rem.n && k < kernels::kDraftSupport; ++k) {
              q_rem_mass += q_rem.probs[k];
            }
          }

          int hit_ch = -1;
          for (int m = 0; m < r; ++m) {
            const int ch          = in->tree.children[cur][m];
            const int32_t d_tok   = in->tree.tokens[ch];
            const bool is_pm      = (in->tree.child_is_point_mass[cur][m] != 0);

            // Target residual probability p_cur(d_tok).
            int p_hit_j = -1;
            float p_d   = 0.0f;
            for (int j = 0; j < S; ++j) {
              if (cand_idx[j] == d_tok) {
                p_hit_j = j;
                p_d     = p_cur[j];
                break;
              }
            }

            // Proposal probability q^{(m)}(d_tok).
            int q_hit_k = -1;
            float q_d   = 1.0f;
            bool use_q  = (!is_pm && q_rem.n > 0 && q_rem_mass > 1e-12f);
            if (use_q) {
              for (int k = 0; k < q_rem.n && k < kernels::kDraftSupport; ++k) {
                if (q_rem.ids[k] == d_tok) {
                  q_hit_k = k;
                  q_d     = q_rem.probs[k] / q_rem_mass;
                  break;
                }
              }
              if (q_hit_k < 0) {
                use_q = false;
                q_d   = 1.0f;
              }
            }

            const float u_m = kernels::sampling_uniform(
                cfg.seed, p0 + depth + 1, kernels::kSamplePurposeSpeculativeAccept,
                static_cast<uint32_t>(m));
            if (u_m * q_d < p_d) {
              hit_ch = ch;
              break;
            }

            // Rejected child m: update residual p^{(m+1)} = norm(max(0, p^{(m)} - q^{(m)})).
            float p_next[kernels::kSamplerCandidateCap];
            float z = 0.0f;
            if (!use_q) {
              // Point-mass proposal delta_{d_tok}: zero p_cur[p_hit_j] and renormalize.
              for (int j = 0; j < S; ++j) {
                p_next[j] = (j == p_hit_j) ? 0.0f : p_cur[j];
                z += p_next[j];
              }
            } else {
              const float inv_qm = 1.0f / q_rem_mass;
              for (int j = 0; j < S; ++j) {
                float q_x = 0.0f;
                const int32_t tok_j = cand_idx[j];
                for (int k = 0; k < q_rem.n && k < kernels::kDraftSupport; ++k) {
                  if (q_rem.ids[k] == tok_j) {
                    q_x = q_rem.probs[k] * inv_qm;
                    break;
                  }
                }
                const float diff = fmaxf(0.0f, p_cur[j] - q_x);
                p_next[j]        = diff;
                z += diff;
              }
              // Remove drawn token from q_rem for next without-replacement sibling.
              q_rem_mass -= q_rem.probs[q_hit_k];
              q_rem.probs[q_hit_k] = 0.0f;
            }
            if (z > 1e-12f) {
              const float inv_z = 1.0f / z;
              for (int j = 0; j < S; ++j) p_cur[j] = p_next[j] * inv_z;
            }
          }

          if (hit_ch >= 0) {
            out->licensed[depth]        = in->tree.tokens[hit_ch];
            ++accepted;
            out->commit.path[depth + 1] = hit_ch;
            s_cur                       = hit_ch;
          } else {
            const float u_corr = kernels::sampling_uniform(
                cfg.seed, p0 + depth + 1, kernels::kSamplePurposeSpeculativeCorrection, 0u);
            terminal = kernels::sampling_pick_from_support(cand_idx, p_cur, S, -1, u_corr);
            s_stop   = 1;
          }
        }
      }
      __syncwarp();
      if (s_stop) break;
    }
  }

  if (lane == 0) {
    out->licensed[accepted] = terminal;
    const int32_t produced  = accepted + 1;
    out->licensed_count     = produced;
    out->accepted           = accepted;
    out->anchor             = terminal;
    out->commit.count       = produced;
    if (cfg.token_counts != nullptr) {
      for (int32_t i = 0; i < produced; ++i) {
        const int32_t tok = out->licensed[i];
        if (tok >= 0 && tok < dims::kVocab) atomicAdd(&cfg.token_counts[tok], 1);
      }
    }
    if (ple_history_dev != nullptr) {
      int32_t prev1 = ple_history_dev[slot * 2 + 0];
      int32_t prev2 = ple_history_dev[slot * 2 + 1];
      for (int32_t i = 0; i < produced; ++i) {
        const int32_t tok = in->tree.tokens[out->commit.path[i]];
        prev2             = prev1;
        prev1             = (tok == eos_token) ? eos_token : tok;
      }
      ple_history_dev[slot * 2 + 0] = prev1;
      ple_history_dev[slot * 2 + 1] = prev2;
    }
  }
}

__global__ void gather_dflash_taps_kernel(const __nv_bfloat16* __restrict__ dflash_feat,
                                          const kernels::SpecTreeCommit* __restrict__ commit,
                                          __nv_bfloat16* __restrict__ dst_feat) {
  constexpr int kCols = kernels::kDflashNumTaps * kernels::kDflashHidden;  // 10240
  constexpr int kVec8 = kCols / 8;                                         // 1280
  const int s         = static_cast<int>(blockIdx.x);
  if (s >= commit->count) return;
  const int src_row = commit->path[s];
  const auto* src =
      reinterpret_cast<const uint4*>(dflash_feat + static_cast<std::size_t>(src_row) * kCols);
  auto* dst = reinterpret_cast<uint4*>(dst_feat + static_cast<std::size_t>(s) * kCols);
  for (int i = static_cast<int>(threadIdx.x); i < kVec8; i += static_cast<int>(blockDim.x)) {
    dst[i] = src[i];
  }
}

__global__ void scatter_slot_tree_dists_kernel(
    const int32_t* __restrict__ active_slot_dev, const int32_t* __restrict__ enable_dflash_dev,
    const kernels::SpecTreeDesc* __restrict__ next_tree_dev,
    const kernels::DraftDistribution* __restrict__ tmp_tree_dists,
    kernels::DraftDistribution* __restrict__ slot_tree_dists_pool,
    kernels::DraftDistribution* __restrict__ slot_linear_dists_pool) {
  const int slot = *active_slot_dev;
  if (slot < 0) return;
  const bool en = (enable_dflash_dev == nullptr || *enable_dflash_dev != 0);
  const int tid = static_cast<int>(threadIdx.x);

  // 1. Copy all 16 per-node DraftDistributions into slot_tree_dists_pool[slot * 16 + u].
  if (tid < kernels::kSpecTreeMaxNodes && slot_tree_dists_pool != nullptr) {
    auto* dst = slot_tree_dists_pool + static_cast<std::size_t>(slot) * kernels::kSpecTreeMaxNodes +
                tid;
    if (!en || tmp_tree_dists == nullptr) {
      dst->n = 0;
    } else {
      *dst = tmp_tree_dists[tid];
    }
  }
  __syncthreads();

  // 2. Mirror child-0 spine into slot_linear_dists_pool[slot * 8 + d] for seamless B=1 -> B>1.
  if (tid == 0 && slot_linear_dists_pool != nullptr) {
    auto* ldst = slot_linear_dists_pool + static_cast<std::size_t>(slot) * kStepMaxTokens;
    if (!en || tmp_tree_dists == nullptr || next_tree_dev == nullptr) {
      for (int d = 0; d < kernels::kDflashDraftSlots; ++d) ldst[d].n = 0;
    } else {
      int cur = 0;
      for (int d = 0; d < kernels::kDflashDraftSlots; ++d) {
        if (cur >= 0 && cur < next_tree_dev->num_nodes && next_tree_dev->num_children[cur] > 0) {
          const int ds = static_cast<int>(next_tree_dev->dist_slot[cur]);
          if (ds >= 0 && ds < kernels::kSpecTreeMaxNodes) {
            ldst[d] = tmp_tree_dists[ds];
          } else {
            ldst[d].n = 0;
          }
          cur = next_tree_dev->children[cur][0];
        } else {
          ldst[d].n = 0;
          cur       = -1;
        }
      }
    }
  }
}

}  // namespace

void step_tree_prep(const TreeStepInDev* in, int32_t* slot_token_counts,
                    const int32_t* state_block_tables, int32_t max_pages_per_seq,
                    kernels::SamplingConfig* seq_cfg_out, int32_t* block_table_out,
                    cudaStream_t s) {
  tree_prep_kernel<<<1, 256, 0, s>>>(in, slot_token_counts, state_block_tables, max_pages_per_seq,
                                     seq_cfg_out, block_table_out);
  CUDA_CHECK(cudaGetLastError());
}

void step_tree_verify_accept(const kernels::LocalTopKEntry* local_topk,
                             const kernels::LocalTopKEntry* peer_topk, int32_t K,
                             const TreeStepInDev* in, const kernels::SamplingConfig* seq_cfg,
                             TreeStepOutDev* out,
                             const kernels::DraftDistribution* slot_tree_dists,
                             int32_t* ple_history_dev, int32_t eos_token, cudaStream_t s) {
  tree_verify_accept_kernel<<<1, 32, 0, s>>>(local_topk, peer_topk, K, in, seq_cfg, out,
                                             slot_tree_dists, ple_history_dev, eos_token);
  CUDA_CHECK(cudaGetLastError());
}

void step_gather_dflash_taps(const __nv_bfloat16* dflash_feat,
                             const kernels::SpecTreeCommit* commit, __nv_bfloat16* dst_feat,
                             cudaStream_t s) {
  gather_dflash_taps_kernel<<<static_cast<unsigned>(kernels::kSpecTreeMaxDepth), 256, 0, s>>>(
      dflash_feat, commit, dst_feat);
  CUDA_CHECK(cudaGetLastError());
}

void step_scatter_slot_tree_dists(const int32_t* active_slot_dev, const int32_t* enable_dflash_dev,
                                  const kernels::SpecTreeDesc* next_tree_dev,
                                  const kernels::DraftDistribution* tmp_tree_dists,
                                  kernels::DraftDistribution* slot_tree_dists_pool,
                                  kernels::DraftDistribution* slot_linear_dists_pool,
                                  cudaStream_t s) {
  scatter_slot_tree_dists_kernel<<<1, 32, 0, s>>>(active_slot_dev, enable_dflash_dev, next_tree_dev,
                                                  tmp_tree_dists, slot_tree_dists_pool,
                                                  slot_linear_dists_pool);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::model
