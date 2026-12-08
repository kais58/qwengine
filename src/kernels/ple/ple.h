#pragma once

// Per-layer n-gram embedding (PLE), applied before layer 1's attention GR.
//
//   E   = 16 FP8-E4M3 rows x 128 scaled by weight_scale (ple_dequant) -> bf16 [T][2048]
//   K   = key(E) bf16 [T][8192], V = value(E) bf16 [T][2048]          (linear area)
//   Kn  = bf16(rmsnorm_2048-groups(K) * norm_key)
//   Qn  = bf16(rmsnorm_2048-groups(X) * norm_query)
//   g_s = sum_d Kn_s * Qn_s / sqrt(2048);  g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
//   GV_s = bf16(sigmoid(g_s) * V)
//   c   = bf16(rmsnorm_2048-groups(GV) * norm_conv)
//   out = GV + silu(w0*c[t-9] + w1*c[t-6] + w2*c[t-3] + w3*c[t])   (depthwise, 8192 channels)
//   X  += out
// All norms use eps 1e-6 with FP32 effective multipliers (1+w). The conv state is the last 9 c
// vectors, BF16 [9][8192] oldest first (zero at sequence start).
#include "kernels/common/spec_tree.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

// E[t][i] = bf16(e4m3(rows[t*2048 + i]) * weight_scale) from raw FP8 E4M3 rows [T][16][128].
// `rows` may live in host-mapped pinned memory or device memory and must be 16-byte aligned.
// E is BF16 [T][2048]. When e_q_codes/e_q_scales are non-null, also writes block-64 dynamic E4M3
// activation quantization of E (full-range max/448 scale) for A8Prequantized ple.key and ple.value.
void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                 cudaStream_t stream, std::uint8_t* e_q_codes = nullptr,
                 float* e_q_scales = nullptr);

// Device-resident contiguous FP8-E4M3 PLE table ([total_rows][128]) + hash parameters.
struct PleDeviceTable {
    const std::uint8_t* data       = nullptr;
    std::int64_t multipliers[3]    = {};
    std::int64_t head_sizes[16]    = {};
    std::int64_t head_offsets[16]  = {};
    std::int32_t eos               = 248046;
    float weight_scale             = 1.0f;
};

// Fused device-side n-gram hash + gather from VRAM-resident FP8 PLE table + BF16 dequant into
// E [T][2048] (+ optional block-64 dynamic E4M3 activation quantization when e_q_codes != null).
// When `history_dev` is non-null (CUDA-graph decode/verify), reads {prev1, prev2}
// from device memory; otherwise uses {prev1_host, prev2_host} directly (eager prefill).
void ple_gather_dequant(const PleDeviceTable& table, const std::int32_t* tokens, std::int32_t T,
                        const std::int32_t* history_dev, std::int32_t prev1_host,
                        std::int32_t prev2_host, __nv_bfloat16* E, cudaStream_t stream,
                        std::uint8_t* e_q_codes = nullptr, float* e_q_scales = nullptr);

// Batched n-gram hash + gather + BF16 dequant across B sequences, each T_per_seq tokens, in one
// launch. `history_dev` holds per-sequence {prev1, prev2} pairs: indexed by `active_slots[b]` when
// `active_slots != nullptr` (`[max_slots][2]`) or by `b` when `active_slots == nullptr` (`[B][2]`).
void ple_gather_dequant_batched(const PleDeviceTable& table, const std::int32_t* tokens,
                                std::int32_t B, std::int32_t T_per_seq,
                                const std::int32_t* history_dev, __nv_bfloat16* E,
                                cudaStream_t stream,
                                const std::int32_t* active_slots = nullptr);

struct PleMixWeights {
    const float* norm_key    = nullptr; // [8192] (1+w)
    const float* norm_query  = nullptr; // [8192] (1+w)
    const float* norm_conv   = nullptr; // [8192] (1+w)
    const float* conv_weight = nullptr; // [8192][4], tap 3 multiplies c[t]
};

// Workspace for ple_mix over T tokens (per-(token, stream) gate values).
[[nodiscard]] std::size_t ple_mix_workspace_bytes(std::int32_t T);

/**
 * X FP32 [T][4][2048] += out (see above). K bf16 [T][8192], V bf16 [T][2048]. c_record
 * receives c, BF16 [T][8192]; column t's conv reads c_record for t-9+3j >= 0 and
 * conv_state[9 + t-9+3j] otherwise.
 *   commit_state == false (decode/verify, T <= kMaxStepTokens): conv_state is read only;
 *     ple_fold later commits the accepted prefix of c_record.
 *   commit_state == true (prefill chunk, any T): afterwards conv_state = last 9 of
 *     (conv_state || c[0:T]).
 */
void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_record, std::int32_t T,
             bool commit_state, void* workspace, std::size_t workspace_bytes,
             cudaStream_t stream, bool discard_k = false);

// Prefill fused PLE mix + Layer-1 attn_gr norm + inject + optional block-64 E4M3 quantization of
// Xn straight from the updated X registers (eliminates Layer-1's 64 MiB X re-read and gr_norm +
// fp8_a8_quantize launches). Always commits conv_state.
struct PleNextGrNormParams {
    const float* hc_norm        = nullptr;  // [8192]
    const __nv_bfloat16* inject = nullptr;  // [4][8192]
    __nv_bfloat16* Xn           = nullptr;  // [T][8192]
    float* inj_out              = nullptr;  // [T][4]
    std::uint8_t* xn_q_codes    = nullptr;  // [T][8192] optional
    float* xn_q_scales          = nullptr;  // [128][T] optional
};

void ple_mix_gr_norm(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* conv_state, __nv_bfloat16* c_record,
                     std::int32_t T, const PleNextGrNormParams& next_gr, void* workspace,
                     std::size_t workspace_bytes, cudaStream_t stream, bool discard_k = true);

// Batched PLE mix across B sequences (each T_per_seq tokens) in one launch per phase.
// `conv_state_pool` is BF16 [max_slots][9][8192] indexed by `active_slots[b]` (or `b` if null).
// `c_record` is BF16 [B][T_per_seq][8192]; `workspace` must hold ple_mix_workspace_bytes(B*T_per_seq).
void ple_mix_batched(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* conv_state_pool,
                     __nv_bfloat16* c_record, const std::int32_t* active_slots, std::int32_t B,
                     std::int32_t T_per_seq, bool commit_state, void* workspace,
                     std::size_t workspace_bytes, cudaStream_t stream);

// conv_state = last 9 of (conv_state || c_record[0:n]) with n = clamp(*n_commit, 0, max_commit)
// read from device memory (accepted drafts + 1). c_record is BF16 [>= max_commit][8192].
void ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream);

// Batched PLE conv-state fold across B sequences in one launch: for each sequence b, commits
// clamp(n_commits[b], 0, max_commit > 0 ? max_commit : T_per_seq) rows from c_record[b] into
// conv_state_pool[active_slots[b]].
void ple_fold_batched(__nv_bfloat16* conv_state_pool, const __nv_bfloat16* c_record,
                      const std::int32_t* active_slots, const std::int32_t* n_commits,
                      std::int32_t B, std::int32_t T_per_seq, cudaStream_t stream,
                      std::int32_t max_commit = 0);

// ---------------------------------------------------------------------------------------------
// PLE + QSA Indexer Ring Radix Checkpoint Pool:
//   ple_conv_bf16      BF16 [num_slots][9][8192]              (144 KiB / slot)
//   indexer_rings_bf16 BF16 [num_slots][qsa_layers][16][128]  ( 40 KiB / slot for 10 QSA layers)
inline constexpr std::int32_t kPleCheckpointQsaLayers  = 10;
inline constexpr std::size_t kPleConvStateElems        = static_cast<std::size_t>(9) * 8192;
inline constexpr std::size_t kPleIndexerRingElemsLayer = static_cast<std::size_t>(16) * 128;

struct PleCheckpointPool {
    __nv_bfloat16* ple_conv_bf16      = nullptr;
    __nv_bfloat16* indexer_rings_bf16 = nullptr;
    std::int32_t num_slots            = 0;
    std::int32_t qsa_layers           = kPleCheckpointQsaLayers;
};

[[nodiscard]] std::size_t ple_checkpoint_pool_bytes(
    std::int32_t num_slots, std::int32_t qsa_layers = kPleCheckpointQsaLayers);
[[nodiscard]] PleCheckpointPool ple_checkpoint_pool_bind(
    void* backing, std::size_t backing_bytes, std::int32_t num_slots,
    std::int32_t qsa_layers = kPleCheckpointQsaLayers);

// Single vectorized GPU kernel copying active_slot's PLE conv state [9][8192] and optional QSA
// indexer rings [qsa_layers][16][128] to/from ckpt_pool[ckpt_slot].
// When `active_ring_max_slots == 0`, `active_indexer_rings` is slot-major
// `[max_slots][qsa_layers][16][128]`; when `> 0`, it is layer-major
// `[qsa_layers][active_ring_max_slots][16][128]`. Pass `nullptr` to copy only PLE conv state.
void ple_checkpoint_save(const __nv_bfloat16* active_ple_conv_pool,
                         const __nv_bfloat16* active_indexer_rings, std::int32_t active_slot,
                         const PleCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                         cudaStream_t stream, std::int32_t active_ring_max_slots = 0);
void ple_checkpoint_restore(const PleCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                            __nv_bfloat16* active_ple_conv_pool,
                            __nv_bfloat16* active_indexer_rings, std::int32_t active_slot,
                            cudaStream_t stream, std::int32_t active_ring_max_slots = 0);

// ---------------------------------------------------------------------------------------------
// Packed multi-sequence PLE gather + mix (variable Tk per sequence, up to kPleMaxPackedSeqs).
inline constexpr std::int32_t kPleMaxPackedSeqs = 32;

struct PlePackedSeqDesc {
    std::int32_t offset      = 0;  // start row in packed buffers
    std::int32_t length      = 0;  // Tk >= 1
    std::int32_t active_slot = 0;  // slot in conv_state_pool
    std::int32_t prev1       = 248046;
    std::int32_t prev2       = 248046;
    std::int32_t cold_start  = 0;  // 1 -> conv_state is zero
};

struct PlePackedSeqTable {
    PlePackedSeqDesc seqs[kPleMaxPackedSeqs];
    std::int32_t num_seqs = 0;
};

void ple_gather_dequant_packed(const PleDeviceTable& table, const std::int32_t* tokens,
                               const PlePackedSeqTable& seqs, __nv_bfloat16* E,
                               cudaStream_t stream);

void ple_mix_packed(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                    const PleMixWeights& w, __nv_bfloat16* conv_state_pool,
                    __nv_bfloat16* c_record, const PlePackedSeqTable& seqs,
                    void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Speculative tree PLE kernels (M <= kSpecTreeMaxNodes = 16, bit-exact along every tree path).
void ple_gather_dequant_tree(const PleDeviceTable& table, const SpecTreeDesc* tree_dev,
                             std::int32_t M, const std::int32_t* history_dev_pool,
                             __nv_bfloat16* E, cudaStream_t stream);

void ple_mix_tree(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
                  __nv_bfloat16* conv_state_pool, __nv_bfloat16* c_record,
                  const SpecTreeDesc* tree_dev, std::int32_t M, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream);

void ple_fold_tree(__nv_bfloat16* conv_state_pool, const __nv_bfloat16* c_record,
                   const SpecTreeCommit* commit_dev, cudaStream_t stream);

} // namespace qwengine::kernels
