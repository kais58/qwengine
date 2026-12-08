#pragma once

// Persistent device state:
//   - Active per-slot FP32 GDN recurrent + BF16 conv state & verify records (`max_running` slots)
//   - Paged QSA KV caches (`kv_pages` 64-token pages, `kv_heads = 2 / tp_size`) + paged indexer
//     block keys (`kv_pages * 16` blocks) + per-slot raw-key rings (`[num_qsa][max_running][16][128]`)
//   - Per-slot PLE conv state (`[max_running][9][8192]`) & device n-gram history (`[max_running][2]`)
//   - Per-slot DFlash2 sliding-window KV rings (`[5][max_running][2048][256]`)
//   - Optional device BF16 GDN + PLE/indexer checkpoint pools (`gdn_ckpt_slots`)
//   - Optional device BF16 DFlash2 tip ring pool (`dflash_tip_slots`)
//   - Per-slot physical KV block tables (`[max_running][max_pages_per_seq]`)
#include "core/arena.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qwengine::model {

// QSA cache index: main QSA layers 0..9 (layer / 4), MTP = 10.
inline constexpr int32_t kQsaCaches = 11;
inline constexpr int32_t kMtpCache  = 10;

struct StateOptions {
    int32_t max_context            = 131072;  // per-seq max context (rounded up to 64-tok pages)
    kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
    bool has_mtp                   = true;
    bool has_dflash                = false;
    int32_t loop_passes            = 1;       // recurrent core passes (1 = no looping)
    int32_t loop_core_start        = 12;      // inclusive
    int32_t loop_core_end          = 28;      // exclusive
    int32_t tp_size                = 1;       // 1 or 2
    int32_t max_running            = 1;       // 1 (legacy single-seq) .. 32 (continuous batching)
    int32_t kv_pages               = 0;       // 0 = max_context / 64; >0 = explicit paged KV pool
    int32_t gdn_ckpt_slots         = 0;       // 0 = disabled; >0 = BF16 GDN + PLE checkpoint pool
    int32_t dflash_tip_slots       = 0;       // 0 = disabled; >0 = BF16 DFlash2 tip ring pool
};

struct QsaLayerState {
    kernels::QsaKvCache kv;
    __nv_bfloat16* ring       = nullptr;  // [max_running][16][128] (slot 0 for legacy single-seq)
    __nv_bfloat16* block_keys = nullptr;  // [kv_pages * 16][128]
};

// A position-major plane of the state: tokens < n occupy its first
// ceil(n / 64) * 64 * bytes_per_token bytes.
struct PositionRegion {
    std::size_t offset          = 0;  // from the start of the state allocation
    std::size_t bytes           = 0;
    std::size_t bytes_per_token = 0;
};

class ModelState {
public:
    static std::size_t device_bytes(const StateOptions& options);
    // Every KV plane and indexer block-key array (address order).
    static std::vector<PositionRegion> position_regions(const StateOptions& options);

    // `memory`: device_bytes(options) zero-filled, 256-byte aligned device bytes owned by caller;
    // null allocates them.
    explicit ModelState(const StateOptions& options, void* memory = nullptr);
    ModelState(const ModelState&)            = delete;
    ModelState& operator=(const ModelState&) = delete;

    // New single-sequence reset: zeroes everything outside position_regions.
    // GDN step control: source = destination = slot 0.
    void reset(cudaStream_t stream);

    // Multi-slot checkpoint & active-slot lifecycle helpers (all async on `stream`).
    // `active_loop_passes == 0` saves/restores all allocated loop passes; `1` copies pass 0 only.
    void save_checkpoint(int32_t active_slot, int32_t ckpt_slot, cudaStream_t stream,
                         int32_t active_loop_passes = 0);
    void restore_checkpoint(int32_t ckpt_slot, int32_t active_slot, cudaStream_t stream,
                            int32_t active_loop_passes = 0);
    void save_dflash_tip(int32_t active_slot, int32_t tip_slot, cudaStream_t stream);
    void restore_dflash_tip(int32_t tip_slot, int32_t active_slot, cudaStream_t stream);
    void clear_active_slot(int32_t active_slot, cudaStream_t stream, bool skip_gdn = false,
                           bool skip_dflash = false, bool skip_ple = false);
    void upload_block_table(int32_t active_slot, std::span<const int32_t> pages,
                            int32_t start_logical_page, cudaStream_t stream);

    [[nodiscard]] int32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] int32_t max_blocks() const noexcept { return capacity_ / 4; }
    [[nodiscard]] int32_t max_pages_per_seq() const noexcept { return max_pages_per_seq_; }
    [[nodiscard]] int32_t kv_pages() const noexcept { return kv_pages_; }
    [[nodiscard]] int32_t kv_pool_tokens() const noexcept { return kv_pool_tokens_; }
    [[nodiscard]] int32_t tp_size() const noexcept { return options_.tp_size; }
    [[nodiscard]] int32_t max_running() const noexcept { return max_running_; }
    [[nodiscard]] int32_t gdn_ckpt_slots() const noexcept { return options_.gdn_ckpt_slots; }
    [[nodiscard]] int32_t dflash_tip_slots() const noexcept { return options_.dflash_tip_slots; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] kernels::QsaKvFormat kv_format() const noexcept { return options_.kv_format; }

    // GDN: one state pool + verify record buffer per recurrent loop pass.
    [[nodiscard]] int32_t num_loop_passes() const noexcept { return loop_passes_; }
    [[nodiscard]] const kernels::GdnStatePool& gdn_pool(int32_t pass = 0) const {
        return gdn_pools_.at(std::size_t(pass));
    }
    [[nodiscard]] const kernels::GdnRecords& gdn_records(int32_t pass = 0) const {
        return gdn_records_.at(std::size_t(pass));
    }
    [[nodiscard]] kernels::GdnStepControl* gdn_control() const noexcept { return gdn_control_; }
    [[nodiscard]] float* gdn_recurrent(int32_t gdn_layer, int32_t pass = 0,
                                       int32_t active_slot = 0) const;
    [[nodiscard]] __nv_bfloat16* gdn_conv(int32_t gdn_layer, int32_t pass = 0,
                                          int32_t active_slot = 0) const;

    // QSA caches, indexer rings, and physical block tables.
    [[nodiscard]] int32_t num_qsa_caches() const noexcept { return num_qsa_caches_; }
    [[nodiscard]] int32_t core_gdn_first() const noexcept { return core_gdn_first_; }
    [[nodiscard]] int32_t core_gdn_count() const noexcept { return core_gdn_count_; }
    [[nodiscard]] int32_t qsa_cache_index(int32_t layer, int32_t pass = 0) const;
    [[nodiscard]] const QsaLayerState& qsa(int32_t cache) const {
        return qsa_.at(std::size_t(cache));
    }
    [[nodiscard]] __nv_bfloat16* indexer_rings(int32_t cache) const {
        return qsa_.at(std::size_t(cache)).ring;
    }
    [[nodiscard]] __nv_bfloat16* indexer_ring_slot(int32_t cache, int32_t active_slot) const;
    [[nodiscard]] int32_t* block_tables_dev() const noexcept { return block_tables_dev_; }
    [[nodiscard]] int32_t* block_table_slot(int32_t active_slot) const;

    // PLE conv state pool BF16 [max_running][9][8192] & device n-gram history I32 [max_running][2].
    [[nodiscard]] __nv_bfloat16* ple_conv_state_pool() const noexcept { return ple_state_; }
    [[nodiscard]] __nv_bfloat16* ple_conv_state(int32_t active_slot = 0) const;
    [[nodiscard]] int32_t* ple_history_dev() const noexcept { return ple_history_dev_; }
    [[nodiscard]] int32_t* ple_history_slot(int32_t active_slot) const;

    // DFlash2 sliding-window KV ring pools: BF16 [max_running][2048][256] per layer.
    [[nodiscard]] bool has_dflash() const noexcept { return options_.has_dflash; }
    [[nodiscard]] __nv_bfloat16* dflash_k_ring_pool(int32_t layer) const {
        return dflash_k_.at(std::size_t(layer));
    }
    [[nodiscard]] __nv_bfloat16* dflash_v_ring_pool(int32_t layer) const {
        return dflash_v_.at(std::size_t(layer));
    }
    [[nodiscard]] __nv_bfloat16* dflash_k_ring(int32_t layer, int32_t active_slot = 0) const;
    [[nodiscard]] __nv_bfloat16* dflash_v_ring(int32_t layer, int32_t active_slot = 0) const;

    // Device checkpoint pools (only populated when gdn_ckpt_slots > 0).
    [[nodiscard]] const kernels::GdnCheckpointPool& gdn_ckpt_pool(int32_t pass = 0) const {
        if (pass == 0 && gdn_ckpt_pools_.empty()) return empty_gdn_ckpt_pool_;
        return gdn_ckpt_pools_.at(std::size_t(pass));
    }
    [[nodiscard]] const kernels::PleCheckpointPool& ple_ckpt_pool() const noexcept {
        return ple_ckpt_pool_;
    }

    // Raw device regions for legacy single-sequence session snapshots (slot 0).
    struct Region {
        void* data;
        std::size_t bytes;
    };
    [[nodiscard]] std::vector<Region> snapshot_regions() const;

private:
    void require_active_slot(int32_t active_slot, const char* what) const;

    StateOptions options_;
    int32_t capacity_          = 0;
    int32_t max_pages_per_seq_ = 0;
    int32_t kv_pages_          = 0;
    int32_t kv_pool_tokens_    = 0;
    int32_t max_running_       = 1;
    int32_t loop_passes_       = 1;
    int32_t base_qsa_caches_   = kQsaCaches;
    int32_t core_qsa_first_    = 0;
    int32_t core_qsa_count_    = 0;
    int32_t core_gdn_first_    = 0;
    int32_t core_gdn_count_    = 0;
    int32_t num_qsa_caches_    = kQsaCaches;
    DeviceBuffer buffer_;  // when the state owns its memory
    unsigned char* base_       = nullptr;
    std::size_t bytes_         = 0;
    std::vector<kernels::GdnStatePool> gdn_pools_;
    std::vector<kernels::GdnRecords> gdn_records_;
    kernels::GdnStepControl* gdn_control_ = nullptr;
    std::vector<QsaLayerState> qsa_;
    __nv_bfloat16* indexer_rings_ = nullptr;  // [num_qsa][max_running][16][128]
    __nv_bfloat16* ple_state_     = nullptr;  // [max_running][9][8192]
    int32_t* ple_history_dev_     = nullptr;  // [max_running][2]
    int32_t* block_tables_dev_    = nullptr;  // [max_running][max_pages_per_seq]
    std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_k_{};
    std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_v_{};
    std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_tip_k_{};
    std::array<__nv_bfloat16*, kernels::kDflashLayers> dflash_tip_v_{};
    unsigned char* dflash_ring_base_ = nullptr;
    std::size_t dflash_ring_bytes_   = 0;
    std::vector<kernels::GdnCheckpointPool> gdn_ckpt_pools_;
    kernels::GdnCheckpointPool empty_gdn_ckpt_pool_{};
    kernels::PleCheckpointPool ple_ckpt_pool_{};
    std::size_t gdn_pool_bytes_ = 0;
};

}  // namespace qwengine::model
