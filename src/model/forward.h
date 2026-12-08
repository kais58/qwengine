#pragma once

// Composition of the Qwen4-35B-A3B forward pass: embedding, 40 decoder layers
// (PLE at layer 1, attention GR, GDN or QSA mixer, MLP GR, GPU-resident NVFP4 MoE),
// final mixer + lm_head, MTP draft layer, DFlash2 block-diffusion drafter,
// TP=2 dual-rail RDMA AllReduce + GR-write fusion, Vision embed scatter + 3D mRoPE,
// and continuous-batching multi-sequence decode/verify forward.
// Every launch goes to the caller's stream; nothing allocates or synchronizes, so decode/verify
// and batched decode/verify bodies are 100% CUDA-graph capturable.
#include "comm/rdma_transport.h"
#include "kernels/common/spec_tree.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "model/dflash_weights.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "model/weights.h"
#include "model/workspace.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>

namespace qwengine::model {

// Optional runtime directional ablation over residual-stream writes (used for Heretic search and
// runtime sidecar serving; null during standard inference = zero overhead).
struct RuntimeAblation {
    const float* dir_attn  = nullptr;  // device FP32 [40][2048], unit vectors (rank-1)
    const float* w_attn    = nullptr;  // device FP32 [40]
    const float* dir_mlp   = nullptr;  // device FP32 [40][2048], unit vectors (rank-1)
    const float* w_mlp     = nullptr;  // device FP32 [40]
    const float* dir2_attn = nullptr;  // optional orthogonal rank-2 [40][2048]
    const float* w2_attn   = nullptr;  // optional device FP32 [40]
    const float* dir2_mlp  = nullptr;  // optional orthogonal rank-2 [40][2048]
    const float* w2_mlp    = nullptr;  // optional device FP32 [40]
    uint64_t attn_mask     = ~uint64_t(0);
    uint64_t mlp_mask      = ~uint64_t(0);
};

enum class Pass : uint8_t { Prefill, Decode, Verify };

struct StepIo {
    int32_t T                      = 0;
    const int32_t* tokens          = nullptr;  // device [T]
    const int32_t* positions       = nullptr;  // device [T], consecutive
    Pass pass                      = Pass::Prefill;
    // Prefill only: host copy of positions[T-1] (sizes the indexer score grid).
    int32_t last_position          = 0;
    // VRAM-resident PLE n-gram history: device [2] {prev1, prev2} for graphs, or host scalars for prefill.
    const int32_t* ple_history_dev = nullptr;
    int32_t ple_prev1              = dims::kEosToken;
    int32_t ple_prev2              = dims::kEosToken;
    // Optional double-buffered prefill PLE staging override (null -> ctx_.ple_rows).
    const uint8_t* ple_rows        = nullptr;
    // Optional event recorded on `s` once ple_dequant finishes reading ple_rows.
    cudaEvent_t ple_done           = nullptr;
    // Multi-slot & paged KV support (defaults preserve legacy slot-0 identity behavior).
    int32_t active_slot            = 0;
    const int32_t* block_table     = nullptr;  // device [max_pages_per_seq] (null -> identity)
    // Optional Vision 3D mRoPE & embedding scatter (null/0 -> zero overhead on text).
    const int32_t* mrope_pos            = nullptr;  // device [3][mrope_ld]
    int32_t mrope_ld                    = 0;
    const int32_t* rope_delta_dev       = nullptr;  // device [1]
    const __nv_bfloat16* vision_embeds  = nullptr;  // device [vision_count][2048]
    const int32_t* vision_chunk_pos     = nullptr;  // device [vision_count]
    int32_t vision_count                = 0;
    bool cold_start                     = false;    // Prefill at pos 0: skip reading zero GDN state
    bool capture_dflash                 = true;     // capture 5 target taps when DFlash2 is active
    cudaEvent_t near_done               = nullptr;  // optional event recorded near end of all_layers
    // Optional per-step loop override (0/-1/null => adapter default; loop_depth=1 => skip loop).
    int32_t loop_depth                  = 0;
    float loop_cd_omega                 = -1.0f;
    int8_t loop_cd_ref_first            = -1;
    const float* loop_cd_omega_dev      = nullptr;
};

struct BatchStepIo {
    int32_t B                      = 0;        // bucketed batch size (1..32)
    int32_t T_per_seq              = 1;        // tokens per sequence (1, 4, or 8)
    const int32_t* tokens          = nullptr;  // device [B * T_per_seq]
    const int32_t* positions       = nullptr;  // device [B * T_per_seq] (-1 for padded seqs)
    const int32_t* active_slots    = nullptr;  // device [B] (-1 for padded seqs)
    const int32_t* block_tables    = nullptr;  // device [B][max_pages_per_seq]
    int32_t max_pages_per_seq      = 0;
    const int32_t* ple_history_dev = nullptr;  // device [max_running][2] indexed by active_slots
    const int32_t* rope_deltas     = nullptr;  // optional device [B] per-seq mRoPE delta
    const uint8_t* ple_rows        = nullptr;  // host-mapped PLE fallback when PLE not in VRAM
    bool is_verify                 = false;    // true when T_per_seq > 1 (record, fold after accept)
    bool capture_dflash            = false;    // capture 5 target taps for batched DFlash2
    // Optional per-step loop override (0/-1/null => adapter default; loop_depth=1 => skip loop).
    int32_t loop_depth             = 0;
    float loop_cd_omega            = -1.0f;
    int8_t loop_cd_ref_first       = -1;
    const float* loop_cd_omega_dev = nullptr;
};

struct TreeStepIo {
    int32_t M                          = 0;        // bucketed tree capacity in [1, 16]
    const kernels::SpecTreeDesc* tree  = nullptr;  // device SpecTreeDesc
    const int32_t* tokens              = nullptr;  // device [M] (= tree->tokens)
    const int32_t* positions           = nullptr;  // device [M] (= pos0 + depth[u], -1 unused)
    const int32_t* block_table         = nullptr;  // device [max_pages_per_seq]
    const int32_t* ple_history_dev     = nullptr;  // device [max_running][2]
    const int32_t* rope_delta_dev      = nullptr;  // optional device [1]
    const uint8_t* ple_rows            = nullptr;  // host-mapped PLE fallback when PLE not in VRAM
    bool capture_dflash                = false;    // capture 5 target taps for all M nodes
};

struct PackedPrefillSeq {
    int32_t active_slot        = 0;
    int32_t offset             = 0;  // start row in packed buffers [0 .. M_total)
    int32_t length             = 0;  // T_k (>= 1)
    int32_t start_pos          = 0;  // logical start position of token 0 in this seq
    int32_t ple_prev1          = dims::kEosToken;
    int32_t ple_prev2          = dims::kEosToken;
    const int32_t* block_table = nullptr;  // device [max_pages_per_seq]
    bool cold_start            = false;    // start_pos == 0 cold start: skip GDN/PLE state read
};

struct PackedPrefillIo {
    int32_t M_total              = 0;        // sum of seqs[k].length
    const int32_t* tokens        = nullptr;  // device [M_total]
    const int32_t* positions     = nullptr;  // device [M_total]
    const uint8_t* ple_rows      = nullptr;  // host-mapped [M_total][2048] if PLE not in VRAM
    cudaEvent_t ple_done         = nullptr;  // optional event recorded once ple_dequant finishes reading ple_rows
    const PackedPrefillSeq* seqs = nullptr;
    int32_t num_seqs             = 0;        // K (1..32)
    bool capture_dflash          = false;    // capture 5 target taps when M_total <= dflash_max_ctx_rows
    // Optional per-batch loop override (all sequences in pio share one loop config).
    int32_t loop_depth           = 0;
    float loop_cd_omega          = -1.0f;
    int8_t loop_cd_ref_first     = -1;
};

struct ForwardContext {
    const ModelWeights* weights      = nullptr;
    ModelState* state                = nullptr;
    Workspace* ws                    = nullptr;
    const uint8_t* ple_rows          = nullptr;  // device-visible staged FP8 n-gram rows
    float ple_weight_scale           = 1.0f;
    kernels::PleDeviceTable ple_device_table{};  // non-null data -> GPU-resident PLE gather+dequant
    bool dense_bf16                  = false;
    kernels::Fp8LinearPath fp8_path  = kernels::Fp8LinearPath::Auto;
    kernels::CublasLtContext* cublas = nullptr;
    cudaStream_t bg_stream           = nullptr;
    cudaStream_t aux_stream          = nullptr;
    const RuntimeAblation* ablation  = nullptr;
    const DFlashWeights* dflash      = nullptr;
    const LoopWeights* loop          = nullptr;
    const comm::RdmaTransport* comm  = nullptr;
    int tp_size                      = 1;
    int tp_rank                      = 0;
};

class Forward {
public:
    explicit Forward(const ForwardContext& ctx);
    ~Forward();
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    void set_workspace(Workspace& workspace) noexcept { ctx_.ws = &workspace; }
    void set_ablation(const RuntimeAblation* ablation) noexcept { ctx_.ablation = ablation; }
    void set_gr_read_hook(std::function<void(int32_t layer, int32_t kind, int32_t T)> hook) {
        gr_read_hook_ = std::move(hook);
    }
    void set_proj_in_hook(
        std::function<void(int32_t layer, int32_t kind, const __nv_bfloat16* x, int32_t K, int32_t T)> hook) {
        proj_in_hook_ = std::move(hook);
    }

    void embed(const StepIo& io, cudaStream_t s);
    void layer(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass = 0,
               bool capture_dflash = true, bool skip_attn_gr_norm = false,
               const GrWeights* next_attn_gr = nullptr, bool skip_attn_gr_read = false);
    void all_layers(const StepIo& io, cudaStream_t s,
                    const std::function<void(int32_t)>& after_layer = {});
    void final_mixer(const MixerWeights& w, const float* X, int32_t rows, __nv_bfloat16* mix_out,
                     cudaStream_t s);
    void lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s);
    void draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s);
    void mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s);
    void mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s);
    void mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s);
    void mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s);

    // DFlash2 context KV materialization (single-seq; active_slot selects ring pool slot).
    void dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                    const int32_t* valid_count_dev, int32_t pos0_host,
                                    cudaStream_t s, int32_t active_slot = 0);
    // DFlash2 5-layer block-diffusion draft + candidate selector (single-seq).
    void dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                            const int32_t* add_count_dev, const uint32_t* seq_dev,
                            const kernels::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                            kernels::DraftDistribution* dists_out, bool use_draft_head,
                            cudaStream_t s, int32_t active_slot = 0,
                            const int32_t* supp_ids_dev   = nullptr,
                            const int32_t* supp_count_dev = nullptr);

    // Continuous-batching multi-sequence decode/verify forward (CUDA-graph capturable).
    // Runs embed + all 40 layers + final_mixer + lm_head -> ws.logits [B*T][V_local].
    void batched_step(const BatchStepIo& bio, cudaStream_t s);

    // Packed multi-request short prefill across K text-only sequences (M_total = sum(T_k)).
    // Runs ONE embed + ONE set of dense/MoE GEMMs + ONE set of TP=2 AllReduces across all K seqs.
    void packed_prefill(const PackedPrefillIo& pio, cudaStream_t s);

    // Packed DFlash2 context KV materialization across K variable-length sequences in pio.
    void packed_dflash_context_materialize(const PackedPrefillIo& pio, cudaStream_t s);

    // Batched DFlash2 context KV materialization across B sequences (T_per_seq rows per seq).
    void batched_dflash_context_materialize(int32_t B, int32_t T_per_seq,
                                            const int32_t* active_slots, const int32_t* pos0_dev,
                                            const int32_t* valid_count_dev, cudaStream_t s);

    // Batched DFlash2 5-layer block-diffusion draft + selector across B sequences (`draft_slots` <= 7).
    void batched_dflash_draft(int32_t B, const int32_t* active_slots, const int32_t* anchor_dev,
                              const int32_t* pos0_dev, const int32_t* add_count_dev,
                              const uint32_t* seq_dev, const kernels::SamplingConfig* configs_dev,
                              int32_t* drafts_out, kernels::DraftDistribution* dists_out,
                              bool use_draft_head, cudaStream_t s,
                              int32_t draft_slots           = kernels::kDflashDraftSlots,
                              const int32_t* supp_ids_dev   = nullptr,
                              const int32_t* supp_count_dev = nullptr);

    // Speculative tree (B=1, M <= 16) verify forward, winning-path QSA commit, compacted DFlash2
    // context materialization, and dynamic Sequoia tree drafting (all 100% CUDA-graph capturable).
    void tree_step(const TreeStepIo& tio, cudaStream_t s);
    void qsa_tree_commit_all(const kernels::SpecTreeCommit* commit_dev,
                             const int32_t* block_table_dev, cudaStream_t s);
    void dflash_tree_context_materialize(const int32_t* active_slot_dev, const int32_t* pos0_dev,
                                         const kernels::SpecTreeCommit* commit_dev, cudaStream_t s);
    void dflash_draft_tree(const int32_t* active_slot_dev, const int32_t* anchor_dev,
                           const int32_t* pos0_dev, const int32_t* add_count_dev,
                           const uint32_t* seq_dev, const kernels::SamplingConfig* cfg_dev,
                           int32_t max_nodes, float greedy_tree_temp,
                           float sampled_temp_scale_override, float sampled_cut_override,
                           kernels::SpecTreeDesc* tree_out,
                           kernels::DraftDistribution* node_dists_out, int32_t* spine_drafts_out,
                           bool use_draft_head, cudaStream_t s);

    // Background branch (verify GDN/PLE folds overlapped with MTP/DFlash2 drafts).
    cudaStream_t fork_background(cudaStream_t s);
    void join_background(cudaStream_t s);

    [[nodiscard]] const ForwardContext& context() const noexcept { return ctx_; }

private:
    Forward() = default;  // Release any acquired events if a later event creation fails.
    void dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
               const kernels::LinearEpilogueParams& ep, cudaStream_t s);
    void gr_front(const float* X, int32_t T, const float* hc_norm, const __nv_bfloat16* inject,
                  const Fp8Weight& down, cudaStream_t s);
    void gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s,
                 bool skip_norm = false, bool prequantized = false);
    void ple(const StepIo& io, cudaStream_t s, const GrWeights* next_attn_gr = nullptr,
             bool* out_gr_prequantized = nullptr);
    void gdn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass = 0,
             const GrWeights* next_mlp_gr = nullptr);
    void qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
             cudaStream_t s, const GrWeights* next_mlp_gr = nullptr);
    void moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s,
             const GrWeights* next_attn_gr = nullptr);
    void batched_ple(const BatchStepIo& bio, cudaStream_t s);
    void batched_gdn(int32_t l, const BatchStepIo& bio, cudaStream_t s, int32_t loop_pass = 0,
                     const GrWeights* next_mlp_gr = nullptr);
    void batched_qsa(int32_t l, const BatchStepIo& bio, cudaStream_t s, int32_t loop_pass = 0,
                     const GrWeights* next_mlp_gr = nullptr);
    void tree_ple(const TreeStepIo& tio, cudaStream_t s);
    void tree_gdn(int32_t l, const TreeStepIo& tio, cudaStream_t s);
    void tree_qsa(int32_t l, const TreeStepIo& tio, cudaStream_t s);
    void apply_loop_workspace_entry(int32_t pass_idx, int32_t T, cudaStream_t s);
    void apply_loop_mixer(const LoopMixerLayerWeights& m, int32_t pass_idx, int32_t T,
                          cudaStream_t s);

    cudaStream_t fork_aux(Pass pass, int32_t T, cudaStream_t s);
    void join_aux(cudaStream_t s);
    bool can_pipe_tp2_ar_gr(int32_t T, Pass pass, std::uint32_t slot, const GrWeights* next_gr,
                            bool ablate) const;
    void tp2_consume_ar_stripes(std::uint32_t slot, float* target_X, int32_t T, int32_t stripe_T,
                                const GrWeights* next_gr, bool pipe_gr, bool ablate,
                                cudaStream_t s);
    void tp2_prefill_attn_proj_and_ar(std::uint32_t slot, const __nv_bfloat16* act_in,
                                      const Fp8Weight& w_proj, float* target_X, int32_t T,
                                      Pass pass, const GrWeights* next_gr, bool ablate,
                                      cudaStream_t s);

    ForwardContext ctx_;
    cudaEvent_t bg_fork_  = nullptr;
    cudaEvent_t bg_join_  = nullptr;
    bool bg_pending_      = false;
    cudaEvent_t aux_fork_ = nullptr;
    cudaEvent_t aux_join_ = nullptr;
    std::function<void(int32_t, int32_t, int32_t)> gr_read_hook_;
    std::function<void(int32_t, int32_t, const __nv_bfloat16*, int32_t, int32_t)> proj_in_hook_;
};

}  // namespace qwengine::model
