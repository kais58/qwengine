#pragma once

// Continuous-batching multi-sequence decode/verify runner with CUDA-graph bucket caching
// (B in {1, 2, 4, 8, 12, 16, 24, 32} x T_per_seq in {1, 4, 8}), TP=2 col-parallel Top-K exchange,
// per-slot penalty counts, and batched DFlash2 block-diffusion speculative decoding.
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/dflash/dflash.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace qwengine::model {

struct BatchDecodeEntry {
    int32_t active_slot = -1;       // [0, state.max_running())
    int32_t position    = 0;        // current token position (anchor's pos)
    int32_t anchor      = 0;        // last committed token (fed at col 0)
    int32_t forced_token = -1;
    int32_t spec_width  = 1;        // requested verify width (1, 4, or 8)
    bool enable_dflash  = false;    // draft next 7-token block with DFlash2
    kernels::SamplingConfig sampling{};  // per-seq sampling params (token_counts managed per-slot)
    uint32_t seq_step   = 0;        // optional monotonic RNG counter (0 => runtime.next_seq())
    int32_t rope_delta  = 0;        // vision 3D mRoPE delta (0 for text)
    int32_t lookup_drafts[kernels::kDflashDraftSlots] = {};
    int32_t lookup_count                              = 0;
    float lookup_log_prob                             = 0.0f;
    bool lookup_confident                             = false;
};

struct BatchDecodeOutput {
    int32_t active_slot                           = -1;
    int32_t accepted_tokens[kStepMaxTokens]       = {};
    int32_t accepted_count                        = 0;  // 1..spec_width (drafts + 1 bonus/corr)
    int32_t drafts_accepted                       = 0;  // accepted_count - 1
    int32_t next_drafts[kStepMaxTokens]           = {};
    int32_t next_draft_count                      = 0;  // 0 or 7
    double seconds                                = 0.0;

    [[nodiscard]] std::span<const int32_t> tokens() const noexcept {
        return {accepted_tokens, static_cast<std::size_t>(accepted_count)};
    }
};

class BatchStepRunner {
public:
    explicit BatchStepRunner(ModelRuntime& rt, bool use_graphs = true);
    ~BatchStepRunner()                                   = default;
    BatchStepRunner(const BatchStepRunner&)              = delete;
    BatchStepRunner& operator=(const BatchStepRunner&)   = delete;

    // Resets per-slot penalty counts, cached DFlash2 drafts/distributions, and device PLE history
    // when a slot is assigned to a new or restored request.
    void reset_slot(int32_t active_slot, const io::NgramHistory& history,
                    cudaStream_t s = nullptr);

    io::NgramHistory& slot_history(int32_t slot) { return slot_ple_history_.at(slot); }

    // Restores output-token counts before re-sampling a preempted sequence.
    int32_t* restore_penalties(int32_t slot, std::span<const int32_t> history, cudaStream_t stream);

    // Notes `first_token` in the slot's penalty table (when penalties are active) and (when DFlash2
    // is loaded) immediately drafts the initial DFlash2 block so decode step 1 verifies at full width.
    void draft_after_prefill(int32_t active_slot, int32_t first_token, int32_t prompt_len,
                             const kernels::SamplingConfig& sampling, cudaStream_t s = nullptr);

    struct PrefillDraftItem {
        int32_t active_slot             = -1;
        int32_t first_token             = 0;
        int32_t prompt_len              = 0;
        bool enable_dflash              = false;
        kernels::SamplingConfig sampling{};
    };

    // Batched post-prefill penalty note + ONE batched DFlash2 draft across K requests (1..max_running).
    void draft_after_prefill_batch(std::span<const PrefillDraftItem> items,
                                   cudaStream_t s = nullptr);

    // Runs one continuous-batching decode/verify step for `entries` (1 <= B <= max_running).
    // Automatically pads B up to the next captured CUDA-graph bucket in {1,2,4,6,8,12,16,24,32}
    // (with active_slot = -1 for padded entries), coalesces mixed spec_widths into the widest
    // active bucket when context allows, runs TP=2 col-parallel Top-K exchange + exact verification
    // + batched GDN/PLE fold + batched DFlash2, and returns one BatchDecodeOutput per entry.
    std::vector<BatchDecodeOutput> step(std::span<const BatchDecodeEntry> entries);

    // Pre-captures CUDA graphs for the specified (or default) batch x width buckets.
    void warmup_graphs(std::span<const int32_t> batch_buckets = {},
                       std::span<const int32_t> width_buckets = {});

    // Pre-captures CUDA graphs for exact (B, T) bucket pairs.
    void warmup_graph_pairs(std::span<const std::pair<int32_t, int32_t>> pairs);

    void reset_graphs();

    [[nodiscard]] int32_t max_running() const noexcept { return max_running_; }
    [[nodiscard]] bool use_graphs() const noexcept { return use_graphs_; }
    [[nodiscard]] bool spec_conf_enabled() const noexcept { return spec_conf_tau_ > 0.0; }
    [[nodiscard]] bool spec_tree_enabled() const noexcept {
        return spec_tree_mode_ != kernels::SpecTreeMode::Off;
    }

private:
    using GraphKey     = std::tuple<int32_t, int32_t, int32_t>;  // (B_bucket, T_bucket, dflash_en)
    using TreeGraphKey = std::pair<int32_t, int32_t>;            // (M_bucket, dflash_en)

    int32_t select_batch_bucket(int32_t actual_b) const;
    int32_t select_tree_bucket(const kernels::SpecTreeDesc& tree) const noexcept;
    int32_t draft_slots_for(int32_t B_bucket, int32_t T_bucket) const noexcept;
    void enqueue_batch_step(int32_t B_bucket, int32_t T_bucket, bool dflash_en, cudaStream_t s);
    void enqueue_tree_step(int32_t M_bucket, bool dflash_en, cudaStream_t s);
    void execute_bucket(const std::vector<const BatchDecodeEntry*>& group, int32_t T_bucket,
                        const std::vector<std::size_t>& orig_indices,
                        std::vector<BatchDecodeOutput>& outputs);
    void execute_tree_step(const BatchDecodeEntry& e, BatchDecodeOutput& out);

    ModelRuntime& rt_;
    bool use_graphs_           = true;
    bool prune_dflash_slots_   = true;
    int32_t max_running_       = 1;
    int32_t bg_fold_ctas_b1_   = 24;
    int32_t bg_fold_ctas_batch_ = 0;
    int32_t eos_token_         = dims::kEosToken;

    DeviceBuffer dev_;
    MappedHostBuffer host_;
    BatchStepInDev* in_dev_                            = nullptr;
    BatchStepOutDev* out_dev_                          = nullptr;
    kernels::SamplingConfig* seq_cfgs_dev_             = nullptr;  // [kMaxBatchSeqs]
    kernels::SamplingConfig* row_cfgs_dev_             = nullptr;  // [kMaxBatchTokens]
    int32_t* batch_block_tables_dev_                   = nullptr;  // [kMaxBatchSeqs][max_pages_per_seq]
    kernels::DraftDistribution* batch_draft_dists_dev_ = nullptr;  // [kMaxBatchSeqs][7]
    kernels::DraftDistribution* slot_draft_dists_dev_  = nullptr;  // [max_running][8]
    int32_t* slot_token_counts_dev_                    = nullptr;  // [max_running][kVocab]
    void* draft_init_dev_                              = nullptr;  // scratch for draft_after_prefill
    void* draft_init_batch_dev_                        = nullptr;  // scratch for draft_after_prefill_batch
    TreeStepInDev* tree_in_dev_                        = nullptr;
    TreeStepOutDev* tree_out_dev_                      = nullptr;
    kernels::DraftDistribution* tmp_tree_dists_dev_    = nullptr;  // [kSpecTreeMaxNodes]
    kernels::DraftDistribution* slot_tree_dists_dev_   = nullptr;  // [max_running][kSpecTreeMaxNodes]

    BatchStepInDev* in_host_         = nullptr;
    BatchStepOutDev* out_host_       = nullptr;
    const BatchStepInDev* in_mapped_ = nullptr;
    BatchStepOutDev* out_mapped_     = nullptr;
    TreeStepInDev* tree_in_host_         = nullptr;
    TreeStepOutDev* tree_out_host_       = nullptr;
    const TreeStepInDev* tree_in_mapped_ = nullptr;
    TreeStepOutDev* tree_out_mapped_     = nullptr;

    std::vector<std::array<int32_t, kernels::kDflashDraftSlots>> slot_drafts_;
    std::vector<std::array<float, kernels::kDflashDraftSlots>> slot_draft_conf_;
    std::vector<std::array<float, kernels::kDflashDraftSlots>> slot_draft_expected_;
    std::vector<int32_t> slot_draft_count_;
    std::vector<kernels::SpecTreeDesc> slot_tree_;
    std::vector<bool> slot_has_tree_;
    std::vector<bool> slot_counts_dirty_;
    std::vector<io::NgramHistory> slot_ple_history_;

    double spec_conf_tau_ = 0.0;
    int32_t spec_conf_kmin_ = 2;

    kernels::SpecTreeMode spec_tree_mode_ = kernels::SpecTreeMode::Off;
    bool spec_tree_force_linear_          = false;
    int32_t spec_tree_min_m_            = 3;
    int32_t spec_tree_max_m_            = 8;     // Tile<=8 bit-exact fast path (up to 16 via env)
    float spec_tree_greedy_temp_        = 0.75f; // calibrated for DFlash2 selector temperature
    float spec_tree_sampled_scale_      = 0.0f;  // 0 => inherit cfg.draft_temp_scale (0.60)
    float spec_tree_sampled_cut_        = 1.0f;  // 1.0 => preserve all top-16 candidates for branching
    float spec_tree_lat_slope_          = 1.0f;  // scales empirical L(M) slope around M=8
    float spec_tree_pl_min_prob_        = 0.50f; // min PromptLookup prob to graft

    std::map<GraphKey, std::unique_ptr<DecodeGraphExecutable>> graphs_;
    std::map<TreeGraphKey, std::unique_ptr<DecodeGraphExecutable>> tree_graphs_;
};

}  // namespace qwengine::model
