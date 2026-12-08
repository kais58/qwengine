#pragma once

// Device-resident weights and metadata for a pre-folded 4-stream recurrent-depth loop adapter
// (`loop_adapter_mlx.safetensors` + `loop_adapter_mlx.json`, supporting both Open-Channel v4
// `mlx/default_t{2,3}` and `sushi/default_t{2,3}` zero-LoRA sidecars).

#include "core/arena.h"
#include "model/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace qwengine::model {

struct LoopConfig {
    std::int32_t num_passes      = 1;     // total core passes T (1 = disabled, 2 or 3 typical)
    std::int32_t core_start      = 12;    // inclusive
    std::int32_t core_end        = 28;    // exclusive
    std::int32_t hc_count        = 4;
    std::int32_t hidden_size     = 2048;
    std::int32_t entry_rank      = 128;
    std::int32_t mixer_rank      = 128;
    bool mul_ref_rms             = false; // true: s_hat_mode == "mul_ref_rms", false: "rms_match"
    bool delta_rms_match         = true;
    bool sushi_compat            = false;
    bool mixer_from_core_exit    = true;  // true: "core_exit", false: "layer_tap"
    float loop_cd_omega          = 0.0f;
    bool loop_cd_ref_first       = true;  // true: "first" (s_0), false: "prev" (s_{T-2})
    bool loop_cd_rms_global      = false; // false: "per_stream", true: "global"
    std::vector<std::int32_t> mixer_layers;
};

struct LoopEntryPassWeights {
    const float* gs_tanh = nullptr;  // FP32 [8192]
    const float* gm_eff  = nullptr;  // FP32 [8192] (already tanh'd when delta_rms_match)
};

struct LoopMixerPassWeights {
    const float* gamma_eff           = nullptr;  // FP32 [8192] (already tanh'd when delta_rms_match)
    const float* one_plus_dkappa_eff = nullptr;  // FP32 [8192] (already 1+tanh(dk) when delta_rms_match)
};

struct LoopMixerLayerWeights {
    std::int32_t layer_idx  = -1;
    const float* norm_1p    = nullptr;  // FP32 [8192] (1.0f + norm.weight)
    Bf16Weight mix_a;                   // BF16 [R, 8192] (transposed from mix_a_t [8192, R])
    Bf16Weight mix_b;                   // BF16 [8192, R] (transposed from mix_b_t [R, 8192])
    // Indexed by extra pass slot (pass_idx - 1), length = num_passes - 1.
    std::vector<LoopMixerPassWeights> passes;
};

struct LoopLoadOptions {
    std::int32_t depth_override            = 0;             // 0 = use sidecar default
    std::optional<float> cd_omega_override = std::nullopt;
    std::optional<bool> cd_ref_first_override = std::nullopt;
};

class LoopWeights {
public:
    // Lightweight host-only metadata probe (no GPU allocation) for memory auto-sizing before load.
    static LoopConfig probe_config(const std::filesystem::path& loop_dir,
                                   const LoopLoadOptions& opt = {});

    static LoopWeights load(const std::filesystem::path& loop_dir, cudaStream_t stream,
                            const LoopLoadOptions& opt = {});

    LoopWeights()                              = default;
    LoopWeights(LoopWeights&&) noexcept        = default;
    LoopWeights& operator=(LoopWeights&&) noexcept = default;

    [[nodiscard]] bool loaded() const noexcept { return entry_a_.data != nullptr && cfg_.num_passes >= 2; }
    [[nodiscard]] const LoopConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] std::int32_t num_passes() const noexcept { return loaded() ? cfg_.num_passes : 1; }
    [[nodiscard]] std::int32_t core_start() const noexcept { return cfg_.core_start; }
    [[nodiscard]] std::int32_t core_end() const noexcept { return cfg_.core_end; }

    [[nodiscard]] const float* entry_norm_s_1p() const noexcept { return entry_norm_s_1p_; }
    [[nodiscard]] const float* entry_norm_a_1p() const noexcept { return entry_norm_a_1p_; }
    [[nodiscard]] const Bf16Weight& entry_a() const noexcept { return entry_a_; }
    [[nodiscard]] const Bf16Weight& entry_b() const noexcept { return entry_b_; }
    [[nodiscard]] const LoopEntryPassWeights& entry_pass(std::int32_t pass_idx) const {
        return entry_passes_.at(std::size_t(pass_idx - 1));
    }

    // Returns pointer to mixer weights if `layer_idx` has a CrossPassMixer, else nullptr.
    [[nodiscard]] const LoopMixerLayerWeights* mixer_for_layer(std::int32_t layer_idx) const noexcept {
        if (layer_idx < 0 || layer_idx >= 40) return nullptr;
        const std::int32_t idx = mixer_slot_[std::size_t(layer_idx)];
        return idx >= 0 ? &mixers_[std::size_t(idx)] : nullptr;
    }

    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return dev_.bytes; }
    [[nodiscard]] std::uint64_t bytes_read() const noexcept { return bytes_read_; }

private:
    LoopConfig cfg_;
    DeviceBuffer dev_;
    const float* entry_norm_s_1p_ = nullptr;
    const float* entry_norm_a_1p_ = nullptr;
    Bf16Weight entry_a_;
    Bf16Weight entry_b_;
    std::vector<LoopEntryPassWeights> entry_passes_;
    std::vector<LoopMixerLayerWeights> mixers_;
    std::array<std::int32_t, 40> mixer_slot_{};
    std::uint64_t bytes_read_ = 0;
};

}  // namespace qwengine::model
