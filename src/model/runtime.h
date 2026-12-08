#pragma once

// ModelRuntime owns everything one loaded Qwen4-35B-A3B model needs: GPU-resident weights (FP8
// dense + NVFP4 routed experts + optional MTP/DFlash2/Loop/Vision), optional TP=2 dual-rail RDMA
// transport, mmap/VRAM FP8 PLE n-gram table, multi-slot paged state + checkpoint pools, workspace,
// and the Forward composer. It runs eager prefill chunks (both legacy single-seq and multi-slot
// paged); decode/verify CUDA graphs are built on top of it by StepRunner (single-seq) and
// BatchStepRunner (continuous batching B = 1..32).
#include "comm/rdma_transport.h"
#include "core/arena.h"
#include "core/host_memory.h"
#include "io/ple_store.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/qsa/qsa.h"
#include "model/config.h"
#include "model/dflash_weights.h"
#include "model/forward.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "model/vision_encoder.h"
#include "model/weights.h"
#include "model/workspace.h"
#include "qwengine/types.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwengine::model {

struct RuntimeOptions {
    std::filesystem::path model_dir;
    int32_t max_context              = 131072;
    int32_t prefill_chunk            = 4096;
    kernels::QsaKvFormat kv          = kernels::QsaKvFormat::K8V8;
    bool dense_bf16                  = false;
    kernels::Fp8LinearPath fp8_path  = kernels::Fp8LinearPath::Auto;
    bool mtp                         = true;
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head       = true;
    std::filesystem::path loop_dir;
    int32_t loop_depth               = 0;  // 0 = adapter default, 1 = disabled, 2..3 = loop passes
    std::optional<float> loop_cd_omega;
    std::optional<bool> loop_cd_ref_first;
    int32_t logit_rows               = 16;
    int read_threads                 = 8;

    // TP=2 dual-rail RDMA transport options (tp_size == 1 runs standalone solo).
    int tp_size                      = 1;
    int tp_rank                      = 0;
    std::string tp_master_addr       = "192.168.100.10";
    int tp_master_port               = 29550;
    std::string tp_rail_a            = "rocep1s0f0";
    std::string tp_rail_b            = "roceP2p1s0f0";
    int tp_gid_index                 = 3;

    // Continuous-batching multi-slot & paged KV / checkpoint pool options.
    int32_t max_running              = 1;
    int32_t kv_pages                 = 0;  // 0 = compute from max_context
    int32_t gdn_ckpt_slots           = 0;  // 0 = disabled
    int32_t dflash_tip_slots         = 0;  // 0 = disabled

    // Multimodal Qwen4-VL ViT vision encoder.
    bool enable_vision               = true;
};

struct VisionImageInput {
    int32_t grid_h          = 0;
    int32_t grid_w          = 0;
    const uint16_t* patches = nullptr;  // host BF16 [grid_h * grid_w * 1536]
    int32_t token_offset    = 0;        // prompt token offset of first <|image_pad|>
    int32_t token_count     = 0;        // (grid_h / 2) * (grid_w / 2)
};

struct VisionPrefillInput {
    // Full-prompt 3D mRoPE positions (length = prompt_len).
    const int32_t* mrope_t             = nullptr;
    const int32_t* mrope_h             = nullptr;
    const int32_t* mrope_w             = nullptr;
    int32_t prompt_len                 = 0;
    int32_t rope_delta                 = 0;
    // Pre-encoded GPU vision embeddings for uncached images beyond reused prefix.
    const __nv_bfloat16* vision_embeds = nullptr;  // device [total_vision_tokens, 2048]
    const int32_t* vision_token_pos    = nullptr;  // host [total_vision_tokens], ascending
    int32_t total_vision_tokens        = 0;
};

struct VisionChunkInput {
    // 3D mRoPE positions: either chunk-local (length >= T, optional block-start at index T) when
    // full_prompt_mrope == false, or full-prompt arrays indexed by start_pos + t when true.
    const int32_t* mrope_t             = nullptr;
    const int32_t* mrope_h             = nullptr;
    const int32_t* mrope_w             = nullptr;
    int32_t mrope_len                  = 0;
    bool full_prompt_mrope             = false;
    int32_t rope_delta                 = 0;
    // Pre-encoded GPU vision embeddings for image tokens inside this chunk.
    const __nv_bfloat16* vision_embeds = nullptr;  // device [vision_count, 2048]
    const int32_t* vision_chunk_pos    = nullptr;  // host [vision_count], values in [0, T)
    int32_t vision_count               = 0;
};

struct EncodedVisionBatch {
    const __nv_bfloat16* embeds = nullptr;  // device pointer owned by ModelRuntime
    std::vector<int32_t> token_positions;   // host prompt token positions, ascending
};

struct PackedPrefillRequest {
    int32_t active_slot = -1;
    std::span<const int32_t> tokens;
    int32_t start_pos = 0;
    io::NgramHistory history{};
    io::NgramHistory* history_out = nullptr;
    kernels::SamplingConfig sampling{};
    uint64_t seed = 0;
    bool enable_dflash = false;
    bool cold_start = false;
    const uint32_t* local_logit_mask = nullptr;
    ResolvedLoopParameters loop{0, 0.0F, true};  // depth == 0 => runtime default
};

struct PrefillHooks {
    std::function<void(int32_t layer, int32_t pos0, int32_t T)> after_layer;
    std::function<void(int32_t pos0, int32_t rows, const float* logits)> on_logits;
    std::function<void(int32_t position)> after_chunk;
    int32_t stop_after_layer = -1;
};

class ModelRuntime {
public:
    explicit ModelRuntime(const RuntimeOptions& options);
    ~ModelRuntime();
    ModelRuntime(const ModelRuntime&)            = delete;
    ModelRuntime& operator=(const ModelRuntime&) = delete;

    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ModelWeights& mutable_weights() noexcept { return weights_; }
    [[nodiscard]] const DFlashWeights& dflash_weights() const noexcept { return dflash_weights_; }
    [[nodiscard]] bool has_dflash() const noexcept { return dflash_weights_.loaded(); }
    [[nodiscard]] const LoopWeights& loop_weights() const noexcept { return loop_weights_; }
    [[nodiscard]] bool has_loop() const noexcept { return loop_weights_.loaded(); }
    [[nodiscard]] ResolvedLoopParameters default_loop_params() const noexcept {
        if (!loop_weights_.loaded()) return ResolvedLoopParameters{1, 0.0F, true};
        const auto& lc = loop_weights_.config();
        return ResolvedLoopParameters{loop_weights_.num_passes(), lc.loop_cd_omega,
                                      lc.loop_cd_ref_first}
            .normalized();
    }
    [[nodiscard]] bool has_vision() const noexcept { return vision_encoder_ != nullptr; }
    [[nodiscard]] std::size_t vision_vram_bytes() const noexcept {
        return vision_encoder_ ? vision_encoder_->vram_bytes() : 0;
    }
    [[nodiscard]] VisionEncoder* vision_encoder() noexcept { return vision_encoder_.get(); }
    [[nodiscard]] comm::RdmaTransport* comm() noexcept { return comm_.get(); }
    [[nodiscard]] const comm::RdmaTransport* comm() const noexcept { return comm_.get(); }
    [[nodiscard]] int tp_size() const noexcept { return options_.tp_size; }
    [[nodiscard]] int tp_rank() const noexcept { return options_.tp_rank; }
    [[nodiscard]] ModelState& state() noexcept { return *state_; }
    [[nodiscard]] const ModelState& state() const noexcept { return *state_; }
    [[nodiscard]] Workspace& ws() noexcept { return workspace_->get(); }
    [[nodiscard]] const WorkspaceBuffer& workspace_buffer() const noexcept { return *workspace_; }
    [[nodiscard]] Forward& forward() noexcept { return *forward_; }
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] io::PleStore& ple_store() noexcept { return *ple_store_; }
    [[nodiscard]] const io::PleStore& ple_store() const noexcept { return *ple_store_; }
    [[nodiscard]] bool ple_in_vram() const noexcept { return ple_vram_.p != nullptr; }
    [[nodiscard]] std::size_t ple_vram_bytes() const noexcept { return ple_vram_.bytes; }
    [[nodiscard]] uint8_t* ple_staging_host() const noexcept {
        return static_cast<uint8_t*>(ple_buf_[0].data());
    }
    [[nodiscard]] const uint8_t* ple_staging_device() const noexcept {
        return static_cast<const uint8_t*>(ple_buf_[0].device_ptr());
    }
    [[nodiscard]] std::size_t host_pinned_bytes() const noexcept {
        return ple_buf_[0].size() + ple_buf_[1].size() +
               (input_staging_[0] ? input_staging_[0]->size() : 0) +
               (input_staging_[1] ? input_staging_[1]->size() : 0);
    }

    // New legacy single-sequence reset: zero all state, position 0, n-gram history at start.
    void reset_sequence();
    [[nodiscard]] int32_t position() const noexcept { return position_; }
    [[nodiscard]] int32_t rope_delta() const noexcept { return rope_delta_; }
    void set_rope_delta(int32_t delta) noexcept { rope_delta_ = delta; }
    [[nodiscard]] const io::NgramHistory& ngram_history() const noexcept { return history_; }

    // Encodes all images whose token spans intersect [min_token_pos, inf) into a reusable GPU buffer.
    EncodedVisionBatch encode_vision(std::span<const VisionImageInput> images,
                                     int32_t min_token_pos = 0);

    // Eager single-sequence prefill of `tokens` at the current position (chunks of prefill_chunk).
    void prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks = nullptr,
                 std::optional<int32_t> next_token = std::nullopt,
                 const VisionPrefillInput* vision  = nullptr,
                 const ResolvedLoopParameters* loop = nullptr);
    [[nodiscard]] int32_t last_rows() const noexcept { return last_rows_; }

    // Multi-slot paged chunked prefill for continuous batching (Wave 2e-2 scheduler).
    // If `block_table` is non-empty, uploads it to `state().block_table_slot(active_slot)` at
    // logical page 0 before running; if empty, uses the already-uploaded block table for the slot.
    // Advances device PLE history for `active_slot` and optionally writes `history_out`.
    // When `compute_last_logits && first_token_out`, runs final_mixer + lm_head (+ TP=2 Top-K
    // exchange) and samples the first generated token into `*first_token_out`.
    void prefill_paged_chunk(int32_t active_slot, std::span<const int32_t> tokens,
                             int32_t start_pos, std::span<const int32_t> block_table,
                             const io::NgramHistory& history, io::NgramHistory* history_out,
                             bool compute_last_logits, const kernels::SamplingConfig* sample_cfg,
                             uint64_t seed, int32_t* first_token_out,
                             const VisionChunkInput* vision = nullptr, bool cold_start = false,
                             const std::function<void(int32_t)>& on_first_token = {},
                             bool sync_after_dflash = true, int32_t block_table_offset = 0,
                             bool async_overlap = false,
                             const uint32_t* local_logit_mask = nullptr,
                             const ResolvedLoopParameters* loop = nullptr);

    // Wait for pinned staging slot `slot` (0 or 1) to finish H2D/PLE reads on GPU.
    void sync_stage_slot(int32_t slot);
    // Wait for the layer-(kLayers-4) overlap event recorded by an async_overlap prefill chunk.
    void sync_prefill_near_done();
    // Synchronize the main compute stream if an overlapped prefill chunk is still in flight.
    void drain_async_prefill();

    // Packed multi-request short prefill (1 <= K <= 32 text-only requests, sum(T_k) <= prefill_chunk).
    // Runs ONE embed + ONE set of dense/MoE GEMMs + ONE set of TP=2 AllReduces across all K seqs,
    // computes last-token logits + sampled first generated token for all K requests in one shot
    // (invoking `on_first_tokens` as soon as host tokens arrive, before DFlash2 KV materialization),
    // advances device PLE history for every active slot, and materializes DFlash2 context KV.
    void prefill_packed_batch(
        std::span<const PackedPrefillRequest> reqs, std::span<int32_t> first_tokens_out,
        const std::function<void(std::span<const int32_t>)>& on_first_tokens = {},
        bool sync_after_dflash = true);

    // Next nonzero step sequence number (used by draft RNG).
    uint32_t next_seq();

    // Advance legacy single-sequence position/history after tokens were committed.
    void commit(std::span<const int32_t> tokens);

    // DFlash2 per-sequence recently-used out-of-draft-vocab token supplement (TP=1 & TP=2).
    void reset_dflash_supplement(std::span<const int32_t> seed_tokens = {});
    void note_dflash_tokens(std::span<const int32_t> tokens);
    void sync_dflash_supplement(cudaStream_t s);
    [[nodiscard]] const std::vector<uint8_t>& dflash_in_draft_vocab() const noexcept {
        return dflash_in_draft_vocab_;
    }

    // Legacy single-sequence session snapshots (slot 0).
    [[nodiscard]] std::size_t snapshot_bytes() const;
    void snapshot_to(void* host) const;
    void restore_from(const void* host, int32_t position, const io::NgramHistory& history);

    [[nodiscard]] std::string summary() const;

private:
    ModelRuntime() = default;  // Own partial CUDA setup through the destructor if initialization throws.
    void prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                       const PrefillHooks* hooks, const VisionPrefillInput* vision,
                       const ResolvedLoopParameters* loop);

    RuntimeOptions options_;
    ModelConfig config_;
    cudaStream_t stream_     = nullptr;
    cudaStream_t bg_stream_  = nullptr;  // lowest priority; verify GDN/PLE folds
    cudaStream_t aux_stream_ = nullptr;  // short parallel branches inside a layer
    std::unique_ptr<comm::RdmaTransport> comm_;
    ModelWeights weights_;
    DFlashWeights dflash_weights_;
    LoopWeights loop_weights_;
    std::unique_ptr<VisionEncoder> vision_encoder_;
    DeviceBuffer vision_embed_buf_;
    std::unique_ptr<io::PleStore> ple_store_;
    DeviceBuffer ple_vram_;
    kernels::PleDeviceTable ple_device_table_{};
    std::unique_ptr<ModelState> state_;
    std::unique_ptr<WorkspaceBuffer> workspace_;
    std::unique_ptr<kernels::CublasLtContext> cublas_;
    MappedHostBuffer ple_buf_[2];
    std::unique_ptr<PinnedHostBuffer> input_staging_[2];
    cudaEvent_t stage_done_[2]       = {nullptr, nullptr};
    cudaEvent_t prefill_near_done_   = nullptr;
    bool prefill_near_done_pending_  = false;
    bool async_tail_pending_         = false;
    int32_t stage_slot_              = 0;
    DeviceBuffer prefill_sample_dev_;  // SamplingConfig + step_counter + token_out
    DeviceBuffer prefill_mask_dev_;
    std::unique_ptr<PinnedHostBuffer> prefill_mask_stage_;
    std::size_t prefill_mask_words_ = 0;
    std::unique_ptr<Forward> forward_;
    io::NgramHistory history_{};
    int32_t position_   = 0;
    int32_t rope_delta_ = 0;
    int32_t last_rows_  = 0;
    uint32_t seq_       = 0;

    // Host tracking for DFlash2 per-sequence supplement (TP=1 only).
    std::vector<uint8_t> dflash_in_draft_vocab_;
    std::vector<uint32_t> dflash_supp_stamp_;
    uint32_t dflash_supp_epoch_ = 1;
    std::array<int32_t, kernels::kDflashMaxSupplement> dflash_supp_ids_{};
    int32_t dflash_supp_count_     = 0;
    int32_t dflash_supp_write_pos_ = 0;
    bool dflash_supp_dirty_        = true;
    std::unique_ptr<PinnedHostBuffer> dflash_supp_stage_;
};

}  // namespace qwengine::model
