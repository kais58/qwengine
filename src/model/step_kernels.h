#pragma once

// Small device-side glue for decode/verify steps: round transition after acceptance, selection of
// the accepted column's MTP state, and single-token step bookkeeping.
#include "core/model_dims.h"
#include "kernels/common/spec_tree.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::model {

inline constexpr int32_t kStepMaxTokens  = dims::kMaxStepTokens;
inline constexpr int32_t kMtpDrafts      = 3;
inline constexpr int32_t kMaxBatchSeqs   = 32;
inline constexpr int32_t kMaxBatchTokens = kMaxBatchSeqs * kStepMaxTokens;  // 256

// Device-resident step inputs, refreshed from device-mapped host memory at the start of every graph.
struct alignas(16) StepInDev {
  int32_t tokens[kStepMaxTokens];     // [anchor, d1..dk]
  int32_t positions[kStepMaxTokens];  // base + j
  int32_t drafts[kStepMaxTokens];     // d1..dk (tokens[1..k])
  int32_t k;                          // drafts in this step (T = k + 1)
  int32_t length;                     // committed length (RNG position base)
  uint32_t seq;                       // exchange sequence number
  int32_t draft_kind;                 // 1: drafts are the previous step's MTP/DFlash drafts d1..dk
  int32_t ple_history[2];             // {prev1, prev2} for VRAM-resident PLE hashing inside graphs
  int32_t rope_delta;                 // vision 3D mRoPE delta for post-vision decode (0 for text)
  float loop_cd_omega;                // runtime LoopCD-Hidden omega (0 = off; keeps 16B alignment)
};

// Device-resident step outputs, stored to device-mapped host memory at the end of every graph.
struct alignas(16) StepOutDev {
  int32_t licensed[kStepMaxTokens];  // accepted drafts then the correction/bonus token
  int32_t licensed_count;            // accepted + 1
  int32_t accepted;
  int32_t anchor;                    // last licensed token (next step's anchor)
  int32_t length;
  int32_t mtp_drafts[kStepMaxTokens];  // next model drafts (3 for MTP, 7 for DFlash2)
  int32_t target[kStepMaxTokens];    // per-column argmax of the verify logits (diagnostics)
  float target_gap[kStepMaxTokens];  // optional diagnostics: top-1 minus top-2 before MTP
  float draft_conf[kStepMaxTokens];  // qwengine-fast: q of each next draft under its proposal
  float draft_conf_expected[kStepMaxTokens];  // qwengine-fast: sum_x q(x)^2 of each proposal
};

// Device scratch of the step (MTP bridge/AR bookkeeping).
struct alignas(16) StepScratch {
  int32_t alignment_ids[kStepMaxTokens];  // MTP bridge input tokens
  int32_t mtp_token[kStepMaxTokens];      // per-column MTP draft
  int32_t ar_positions[4];
  int32_t ar_token[4];
  int32_t bridge_pos;                     // in->positions[0] + out->accepted
  int32_t accept_done;                    // fused greedy verify column barrier (reset to 0)
  int32_t argmax_done[kStepMaxTokens];    // fused greedy argmax CTA barrier (reset to 0)
  unsigned long long argmax_key[kStepMaxTokens];  // fused greedy argmax winning key (reset to 0)
};

// Device-resident distributions the MTP drafts were drawn from. next[i] belongs to
// out.mtp_drafts[i] and is read by the following step's acceptance; bridge[c] is the bridge
// column c's (the column of the accepted count becomes next[0]).
struct alignas(16) StepDraftDists {
  kernels::DraftDistribution bridge[kStepMaxTokens];
  kernels::DraftDistribution next[kStepMaxTokens];
};

// dst <- src, `bytes` a multiple of 16: step inputs/outputs between device memory and
// device-mapped host memory. A kernel moves them, not a memcpy: copy engines serve the expert-swap
// transfers, behind which a small upload waits 30-50 µs.
void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s);

// T = 1 bookkeeping after sample(): licensed = {sampled}, count 1, accepted 0, anchor = sampled,
// length += 1.
void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s);

// Optional verification diagnostics. No launch on the production path.
void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s);

// qwengine-fast: out.draft_conf[j] = probability of out.mtp_drafts[j] in dists[j] (j < slots) and
// out.draft_conf_expected[j] = sum_x dists[j](x)^2 (its expectation before the draft is drawn); both
// 1 when the distribution is empty (greedy drafting). Read on the host to size the next verify.
void step_draft_confidence(const kernels::DraftDistribution* dists, StepOutDev* out, int32_t slots,
                           cudaStream_t s);

// After speculative_accept (verify, T = k + 1): GDN fold commit count = accepted + 1.
void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s);

// MTP round transition: alignment_ids[j] = j < A ? in.tokens[j+1] : out.anchor (j < T);
// ar_positions[i] = in.positions[0] + A + 1 + i.
void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s);

// dst[0] = src[A] for an FP32 [T][8192] stream tensor (A = out->accepted).
void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s);

// Select accepted row A of MTP QSA state (X_mtp -> x_ar, plus q/qkv/q_idx/inj row A -> row 0)
// so MTP indexer_score_topk, qsa_attention, and w.o run at T = 1 instead of T = 4.
void step_select_mtp_qsa(__nv_bfloat16* q, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s);

// Record MTP draft slot `slot` (0..kMtpDrafts-1): out->mtp_drafts[slot] = scratch->ar_token[slot] =
// scratch->mtp_token[0]. When dst != nullptr and src != nullptr, also copies src row 0 -> dst.
void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s);

// Fused raw-greedy (temperature <= 0, no penalties) T=1 argmax + finish_single (+ optional MTP
// transition) in one vectorized float4 launch (replaces 2-launch sample + finish_single + mtp_trans).
void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s);

// Fused raw-greedy verify argmax + greedy accept + length + GDN commit (+ optional MTP transition)
// in one vectorized float4 launch (replaces memset + argmax + memcpy + 2-launch accept + commit + trans).
void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s);

// Fused raw-greedy draft argmax + optional hidden copy (src -> dst) + ar_advance in one launch
// (replaces 2-launch sample_drafts + step_ar_advance).
void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s);

// Draft head construction: dst row i = src row vocab[i] (FP8 codes of k bytes + BF16 scale).
void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales, const int32_t* vocab,
                     int32_t rows, int32_t k, uint8_t* dst_codes, __nv_bfloat16* dst_scales,
                     cudaStream_t s);

// Runtime directional ablation (rank-1 or rank-2 when dir2/weight2 non-null) on a 4-stream GR delta:
//   X[t][s] += delta[t][s] - (*w1) * dot(d1, delta) * d1 - (*w2) * dot(d2, delta) * d2
void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2 = nullptr,
                           const float* weight2 = nullptr);

// Exact FP32 log-softmax top-K extraction per row (out_vals FP32 [rows][K], out_ids I32 [rows][K]).
void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s);

// Exact FP32 log-softmax gathered at ref_ids [rows][K] plus row argmax [rows].
void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s);

// TP=2 single-sequence sampling / speculative verify-accept from exchanged Top-K candidates.
// Handles both T == 1 (decode / first_token) and T > 1 (speculative verify), updating out_dev,
// gdn_control (when non-null and T > 1), and config->token_counts (when non-null).
void step_tp2_verify_accept(const kernels::LocalTopKEntry* local_topk,
                            const kernels::LocalTopKEntry* peer_topk, int32_t T, int32_t K,
                            const StepInDev* in, StepOutDev* out,
                            kernels::GdnStepControl* gdn_control,
                            const kernels::SamplingConfig* config,
                            const kernels::DraftDistribution* draft_dists, int32_t purpose_single,
                            cudaStream_t s);

// ---------------------------------------------------------------------------------------------
// Continuous-batching multi-sequence decode/verify device I/O & glue kernels.

struct alignas(16) BatchStepInDev {
  int32_t tokens[kMaxBatchTokens];                // [B * T], 0 for padded seqs
  int32_t positions[kMaxBatchTokens];             // [B * T], -1 for padded seqs
  int32_t drafts[kMaxBatchTokens];                // [B * T], drafts[b*T + 0..draft_counts[b]-1]
  int32_t mask_row_idx[kMaxBatchTokens];          // [B * T], -1 for unconstrained, >= 0 mask slot
  int32_t active_slots[kMaxBatchSeqs];            // [B], -1 for padded seqs
  int32_t pos0[kMaxBatchSeqs];                    // [B], -1 for padded seqs
  int32_t forced_tokens[kMaxBatchSeqs];           // -1 for ordinary sampling
  int32_t forced_count[kMaxBatchSeqs];            // [B], 0..T-1 deterministic fast-forward drafts
  int32_t draft_counts[kMaxBatchSeqs];            // [B], 0..T-1
  int32_t draft_kind[kMaxBatchSeqs];              // [B], 1 if drafts carry DFlash2 dists
  int32_t enable_dflash[kMaxBatchSeqs];           // [B], 1 if seq drafts next block
  uint32_t seq_steps[kMaxBatchSeqs];              // [B], RNG counter for DFlash2
  int32_t rope_deltas[kMaxBatchSeqs];             // [B], mRoPE delta (0 for text)
  int32_t supp_ids[kernels::kDflashMaxSupplement];  // [512], out-of-draft-vocab supplement ids
  int32_t supp_count;                             // active supplement count (<= 512)
  int32_t supp_pad[3];                            // keep 16B alignment
  kernels::SamplingConfig cfgs[kMaxBatchSeqs];    // [B]
  float loop_cd_omega;                            // runtime LoopCD-Hidden omega for CUDA graphs
  int32_t loop_pad[3];                            // keep 16B alignment
};

struct alignas(16) BatchStepOutDev {
  int32_t licensed[kMaxBatchTokens];              // [B * T]
  int32_t licensed_count[kMaxBatchSeqs];          // [B], 0 for padded seqs, 1..T for active
  int32_t accepted[kMaxBatchSeqs];                // [B], 0..T-1
  int32_t anchor[kMaxBatchSeqs];                  // [B], -1 for padded seqs
  int32_t next_drafts[kMaxBatchSeqs * kernels::kDflashDraftSlots];  // [B][7]
  float draft_conf[kMaxBatchSeqs * kernels::kDflashDraftSlots];     // [B][7] q_j(d_j)
  float draft_conf_expected[kMaxBatchSeqs * kernels::kDflashDraftSlots];  // [B][7] sum q_j(x)^2
  int32_t pad[kMaxBatchSeqs];                     // keep 16B alignment
};

static_assert(sizeof(BatchStepInDev) % 16 == 0, "BatchStepInDev must be 16B-aligned");
static_assert(sizeof(BatchStepOutDev) % 16 == 0, "BatchStepOutDev must be 16B-aligned");

// Expands per-sequence SamplingConfigs into per-row configs (binding per-slot token_counts) and
// gathers each active sequence's physical KV block table from state_block_tables[slot] into
// batch_block_tables[b].
void step_batch_prep(const BatchStepInDev* in, int32_t B, int32_t T_per_seq,
                     int32_t* slot_token_counts, const int32_t* state_block_tables,
                     int32_t max_pages_per_seq, kernels::SamplingConfig* seq_cfgs_out,
                     kernels::SamplingConfig* row_cfgs_out, int32_t* batch_block_tables_out,
                     cudaStream_t s);

// Batched exact Top-K merge + greedy / Leviathan speculative verify-accept across B sequences.
// Works for both TP=1 (peer_topk == nullptr) and TP=2 (peer_topk != nullptr). Updates per-slot
// token_counts and device PLE history [max_running][2].
void step_batched_verify_accept(const kernels::LocalTopKEntry* local_topk,
                                const kernels::LocalTopKEntry* peer_topk, int32_t B,
                                int32_t T_per_seq, int32_t K, const BatchStepInDev* in,
                                const kernels::SamplingConfig* seq_cfgs, BatchStepOutDev* out,
                                const kernels::DraftDistribution* slot_draft_dists,
                                int32_t* ple_history_dev, int32_t eos_token, cudaStream_t s);

// Scatters per-batch DFlash2 draft distributions [B][7] into per-slot storage [max_running][8]
// and optionally records per-slot causal confidence (q_j(d_j) and sum q_j(x)^2) into BatchStepOutDev.
void step_scatter_slot_drafts(int32_t B, const int32_t* active_slots, const int32_t* enable_dflash,
                              const kernels::DraftDistribution* batch_dists,
                              kernels::DraftDistribution* slot_dists, cudaStream_t s,
                              BatchStepOutDev* out_conf = nullptr);

// Scatters per-batch DFlash2 draft distributions [B][7] into per-slot storage [max_running][8]
// and writes causal confidence (q_j(d_j) and sum q_j(x)^2) into raw [B][7] output arrays
// (used by draft_after_prefill_batch).
void step_scatter_slot_drafts_raw(int32_t B, const int32_t* active_slots,
                                  const int32_t* enable_dflash,
                                  const kernels::DraftDistribution* batch_dists,
                                  const int32_t* batch_drafts,
                                  kernels::DraftDistribution* slot_dists, float* conf_out,
                                  float* expected_out, cudaStream_t s);

// Computes causal draft confidence (q_j(d_j) and sum q_j(x)^2) for one slot (draft_after_prefill).
void step_draft_confidence_raw(const kernels::DraftDistribution* dists, const int32_t* drafts,
                               float* conf_out, float* expected_out, int32_t slots,
                               cudaStream_t s);

// Compact batched step copies sized to active (B, T_per_seq) instead of the full 32x8 struct.
void step_copy_batch_in(BatchStepInDev* dst, const BatchStepInDev* src, int32_t B,
                        int32_t T_per_seq, cudaStream_t s);
void step_copy_batch_out(BatchStepOutDev* dst, const BatchStepOutDev* src, int32_t B,
                         int32_t T_per_seq, bool copy_drafts, cudaStream_t s);
void step_copy_batch_draft_out(BatchStepOutDev* dst, const BatchStepOutDev* src, int32_t B,
                               cudaStream_t s);

// Packed prefill helpers: gather K last-token FP32 rows and scatter K device PLE history pairs
// in a single kernel launch each (zero H2D staging buffers).
struct PackedRowGatherTable {
  int32_t row_indices[kMaxBatchSeqs];
  int32_t num_rows = 0;
};

struct PackedPleHistoryItem {
  int32_t active_slot = 0;
  int32_t prev1       = 0;
  int32_t prev2       = 0;
};

struct PackedPleHistoryTable {
  PackedPleHistoryItem items[kMaxBatchSeqs];
  int32_t num_items = 0;
};

void step_gather_rows_f32(const float* src, const PackedRowGatherTable& table, int32_t cols,
                          float* dst, cudaStream_t s);
void step_scatter_ple_history(int32_t* ple_history_pool, const PackedPleHistoryTable& table,
                              cudaStream_t s);

// ---------------------------------------------------------------------------------------------
// Speculative tree (B=1, M <= 16) device I/O & lossless exact tree verification kernels.

struct alignas(16) TreeStepInDev {
  kernels::SpecTreeDesc tree;
  int32_t positions[kernels::kSpecTreeMaxNodes];  // pos0 + depth[u] for u < num_nodes, -1 else
  int32_t forced_token;                           // -1 for normal sampling
  int32_t enable_dflash;                          // 1 if next tree should be drafted
  uint32_t seq_step;                              // RNG counter for DFlash2
  int32_t rope_delta;                             // vision 3D mRoPE delta
  kernels::SamplingConfig cfg;
};

struct alignas(16) TreeStepOutDev {
  int32_t licensed[kernels::kSpecTreeMaxDepth];
  int32_t licensed_count;
  int32_t accepted;
  int32_t anchor;
  int32_t pad0;
  kernels::SpecTreeCommit commit;
  kernels::SpecTreeDesc next_tree;
  int32_t next_spine_drafts[kernels::kDflashDraftSlots];
  int32_t pad1;
};

static_assert(sizeof(TreeStepInDev) % 16 == 0, "TreeStepInDev must be 16B-aligned");
static_assert(sizeof(TreeStepOutDev) % 16 == 0, "TreeStepOutDev must be 16B-aligned");

void step_tree_prep(const TreeStepInDev* in, int32_t* slot_token_counts,
                    const int32_t* state_block_tables, int32_t max_pages_per_seq,
                    kernels::SamplingConfig* seq_cfg_out, int32_t* block_table_out,
                    cudaStream_t s);

// Exact greedy argmax / lossless without-replacement SpecInfer+Sequoia tree verify-accept.
// Populates out->{licensed, licensed_count, accepted, anchor, commit}, updates token_counts, and
// advances device PLE history along commit.path[0..count-1].
void step_tree_verify_accept(const kernels::LocalTopKEntry* local_topk,
                             const kernels::LocalTopKEntry* peer_topk, int32_t K,
                             const TreeStepInDev* in, const kernels::SamplingConfig* seq_cfg,
                             TreeStepOutDev* out,
                             const kernels::DraftDistribution* slot_tree_dists,
                             int32_t* ple_history_dev, int32_t eos_token, cudaStream_t s);

// Compacts winning commit.path[0..count-1] rows from ws.dflash_feat into ws.dflash_feat_tree.
void step_gather_dflash_taps(const __nv_bfloat16* dflash_feat,
                             const kernels::SpecTreeCommit* commit, __nv_bfloat16* dst_feat,
                             cudaStream_t s);

// Scatters newly drafted per-node DraftDistributions [16] into slot_tree_dists_pool[slot * 16]
// AND mirrors the child-0 spine into slot_linear_dists_pool[slot * 8] for seamless B=1 -> B>1.
void step_scatter_slot_tree_dists(const int32_t* active_slot_dev, const int32_t* enable_dflash_dev,
                                  const kernels::SpecTreeDesc* next_tree_dev,
                                  const kernels::DraftDistribution* tmp_tree_dists,
                                  kernels::DraftDistribution* slot_tree_dists_pool,
                                  kernels::DraftDistribution* slot_linear_dists_pool,
                                  cudaStream_t s);

}  // namespace qwengine::model
