#include "model/batch_step_runner.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <spdlog/spdlog.h>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

constexpr std::array<int32_t, 9> kDefaultBatchBuckets{1, 2, 4, 6, 8, 12, 16, 24, 32};

struct alignas(16) DraftInitScratch {
    int32_t anchor;
    int32_t pos0;
    uint32_t seq;
    int32_t active_slot;
    k::SamplingConfig cfg;
    int32_t drafts[k::kDflashDraftSlots];
    float draft_conf[k::kDflashDraftSlots];
    float draft_conf_expected[k::kDflashDraftSlots];
    int32_t pad1;
};

struct alignas(16) BatchDraftInitScratch {
    int32_t active_slots[kMaxBatchSeqs];
    int32_t anchor[kMaxBatchSeqs];
    int32_t pos0[kMaxBatchSeqs];
    int32_t enable_dflash[kMaxBatchSeqs];
    uint32_t seq[kMaxBatchSeqs];
    k::SamplingConfig cfgs[kMaxBatchSeqs];
    int32_t drafts[kMaxBatchSeqs * k::kDflashDraftSlots];
};

struct BatchDevLayout {
    std::size_t in, out, seq_cfgs, row_cfgs, block_tables, batch_dists, slot_dists, counts,
        draft_init, draft_init_batch, tree_in, tree_out, tmp_tree_dists, slot_tree_dists, total;
};

BatchDevLayout build_dev_layout(int32_t max_running, int32_t max_pages_per_seq) {
    BatchDevLayout l{};
    std::size_t off = 0;
    l.in           = off; off = align_up(off + sizeof(BatchStepInDev));
    l.out          = off; off = align_up(off + sizeof(BatchStepOutDev));
    l.seq_cfgs     = off; off = align_up(off + sizeof(k::SamplingConfig) * kMaxBatchSeqs);
    l.row_cfgs     = off; off = align_up(off + sizeof(k::SamplingConfig) * kMaxBatchTokens);
    l.block_tables = off;
    off = align_up(off + sizeof(int32_t) * std::size_t(kMaxBatchSeqs) *
                             std::size_t(std::max<int32_t>(1, max_pages_per_seq)));
    l.batch_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * kMaxBatchSeqs * k::kDflashDraftSlots);
    l.slot_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * std::size_t(max_running) * kStepMaxTokens);
    l.counts = off;
    off = align_up(off + sizeof(int32_t) * std::size_t(max_running) * dims::kVocab);
    l.draft_init = off;
    off = align_up(off + sizeof(DraftInitScratch));
    l.draft_init_batch = off;
    off = align_up(off + sizeof(BatchDraftInitScratch));
    l.tree_in = off;
    off = align_up(off + sizeof(TreeStepInDev));
    l.tree_out = off;
    off = align_up(off + sizeof(TreeStepOutDev));
    l.tmp_tree_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * k::kSpecTreeMaxNodes);
    l.slot_tree_dists = off;
    off = align_up(off + sizeof(k::DraftDistribution) * std::size_t(max_running) *
                             k::kSpecTreeMaxNodes);
    l.total = off;
    return l;
}

bool has_penalties(const k::SamplingConfig& cfg) noexcept {
    return cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
}

}  // namespace

BatchStepRunner::BatchStepRunner(ModelRuntime& rt, bool use_graphs)
    : rt_(rt),
      use_graphs_(use_graphs),
      max_running_(rt.state().max_running()),
      eos_token_(rt.config().eos_token_ids.empty() ? dims::kEosToken
                                                   : rt.config().eos_token_ids.front()) {
    if (max_running_ < 1 || max_running_ > kMaxBatchSeqs) {
        throw std::invalid_argument("BatchStepRunner: state max_running must be in [1, 32]");
    }
    {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 0) {
            bg_fold_ctas_b1_ = std::max(16, sms / 2);
        }
        if (const char* env = std::getenv("QWENGINE_BG_FOLD_CTAS_B1"); env && env[0]) {
            bg_fold_ctas_b1_ = std::max(0, std::atoi(env));
        }
        if (const char* env = std::getenv("QWENGINE_BG_FOLD_CTAS_BATCH"); env && env[0]) {
            bg_fold_ctas_batch_ = std::max(0, std::atoi(env));
        }
        if (const char* env = std::getenv("QWENGINE_DFLASH_PRUNE_SLOTS"); env && env[0]) {
            prune_dflash_slots_ = (env[0] != '0');
        }
    }
    const BatchDevLayout l = build_dev_layout(max_running_, rt_.state().max_pages_per_seq());
    dev_                   = DeviceBuffer(l.total);
    dev_.fill(0);
    auto* b                 = static_cast<unsigned char*>(dev_.p);
    in_dev_                 = reinterpret_cast<BatchStepInDev*>(b + l.in);
    out_dev_                = reinterpret_cast<BatchStepOutDev*>(b + l.out);
    seq_cfgs_dev_           = reinterpret_cast<k::SamplingConfig*>(b + l.seq_cfgs);
    row_cfgs_dev_           = reinterpret_cast<k::SamplingConfig*>(b + l.row_cfgs);
    batch_block_tables_dev_ = reinterpret_cast<int32_t*>(b + l.block_tables);
    batch_draft_dists_dev_  = reinterpret_cast<k::DraftDistribution*>(b + l.batch_dists);
    slot_draft_dists_dev_   = reinterpret_cast<k::DraftDistribution*>(b + l.slot_dists);
    slot_token_counts_dev_  = reinterpret_cast<int32_t*>(b + l.counts);
    draft_init_dev_         = b + l.draft_init;
    draft_init_batch_dev_   = b + l.draft_init_batch;
    tree_in_dev_            = reinterpret_cast<TreeStepInDev*>(b + l.tree_in);
    tree_out_dev_           = reinterpret_cast<TreeStepOutDev*>(b + l.tree_out);
    tmp_tree_dists_dev_     = reinterpret_cast<k::DraftDistribution*>(b + l.tmp_tree_dists);
    slot_tree_dists_dev_    = reinterpret_cast<k::DraftDistribution*>(b + l.slot_tree_dists);

    const std::size_t host_in_off       = 0;
    const std::size_t host_out_off      = align_up(sizeof(BatchStepInDev));
    const std::size_t host_tree_in_off  = host_out_off + align_up(sizeof(BatchStepOutDev));
    const std::size_t host_tree_out_off = host_tree_in_off + align_up(sizeof(TreeStepInDev));
    const std::size_t host_total        = host_tree_out_off + sizeof(TreeStepOutDev);
    host_                               = MappedHostBuffer(host_total);
    auto* hb                            = static_cast<unsigned char*>(host_.data());
    auto* db                            = static_cast<unsigned char*>(host_.device_ptr());
    in_host_                            = reinterpret_cast<BatchStepInDev*>(hb + host_in_off);
    out_host_                           = reinterpret_cast<BatchStepOutDev*>(hb + host_out_off);
    in_mapped_                          = reinterpret_cast<const BatchStepInDev*>(db + host_in_off);
    out_mapped_                         = reinterpret_cast<BatchStepOutDev*>(db + host_out_off);
    tree_in_host_                       = reinterpret_cast<TreeStepInDev*>(hb + host_tree_in_off);
    tree_out_host_                      = reinterpret_cast<TreeStepOutDev*>(hb + host_tree_out_off);
    tree_in_mapped_                     = reinterpret_cast<const TreeStepInDev*>(db + host_tree_in_off);
    tree_out_mapped_                    = reinterpret_cast<TreeStepOutDev*>(db + host_tree_out_off);

    slot_drafts_.assign(std::size_t(max_running_), {});
    slot_draft_conf_.assign(std::size_t(max_running_), {});
    slot_draft_expected_.assign(std::size_t(max_running_), {});
    for (int32_t s = 0; s < max_running_; ++s) {
        slot_draft_conf_[std::size_t(s)].fill(1.0f);
        slot_draft_expected_[std::size_t(s)].fill(1.0f);
    }
    slot_draft_count_.assign(std::size_t(max_running_), 0);
    slot_tree_.assign(std::size_t(max_running_), {});
    slot_has_tree_.assign(std::size_t(max_running_), false);
    slot_counts_dirty_.assign(std::size_t(max_running_), false);
    slot_ple_history_.assign(std::size_t(max_running_), io::NgramHistory::start(eos_token_));

    // Dynamic lossless speculative tree verification (QWENGINE_SPEC_TREE=0|auto|1):
    // Default `auto` on TP>1 + DFlash2: uses Adaptive Sequoia Tree (M in [3..8]) on greedy/low-temp
    // decoding (temp <= 0.35) and high-confidence PromptLookup matches, while retaining V2's
    // SPEC_CONF linear path on high-temp free prose. Override via QWENGINE_SPEC_TREE=0|auto|1.
    if (rt_.has_dflash()) {
        if (rt_.options().tp_size > 1) {
            spec_tree_mode_ = k::SpecTreeMode::Auto;
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE"); env != nullptr && env[0] != '\0') {
            const std::string_view sv(env);
            if (sv == "0" || sv == "off" || sv == "false") {
                spec_tree_mode_ = k::SpecTreeMode::Off;
            } else if (sv == "auto") {
                spec_tree_mode_ = k::SpecTreeMode::Auto;
            } else {
                spec_tree_mode_ = k::SpecTreeMode::All;
            }
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_LINEAR"); env && env[0]) {
            spec_tree_force_linear_ = (env[0] != '0');
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_MAX_M"); env && env[0]) {
            spec_tree_max_m_ =
                std::clamp<int32_t>(std::atoi(env), 3, k::kSpecTreeMaxNodes);
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_MIN_M"); env && env[0]) {
            spec_tree_min_m_ =
                std::clamp<int32_t>(std::atoi(env), 3, spec_tree_max_m_);
        }
        if (spec_tree_min_m_ > spec_tree_max_m_) spec_tree_min_m_ = spec_tree_max_m_;
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_TEMP"); env && env[0]) {
            spec_tree_greedy_temp_ = std::max(0.05f, std::strtof(env, nullptr));
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_SHAPE"); env && env[0]) {
            char* end         = nullptr;
            const float sc    = std::strtof(env, &end);
            const float cut   = (end && *end == '/') ? std::strtof(end + 1, nullptr) : 1.0f;
            if (sc >= 0.0f) spec_tree_sampled_scale_ = sc;
            if (cut > 0.0f) spec_tree_sampled_cut_ = cut;
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_LAT_SLOPE"); env && env[0]) {
            spec_tree_lat_slope_ = std::clamp(std::strtof(env, nullptr), 0.1f, 2.5f);
        }
        if (const char* env = std::getenv("QWENGINE_SPEC_TREE_PL_MIN_P"); env && env[0]) {
            spec_tree_pl_min_prob_ = std::clamp(std::strtof(env, nullptr), 0.0f, 1.1f);
        }
        if (spec_tree_enabled()) {
            const char* mode_str = (spec_tree_mode_ == k::SpecTreeMode::Auto) ? "auto" : "all";
            spdlog::info(
                "BatchStepRunner B=1 spec tree ({}): M=[{}, {}], greedy_T={:.2f}, "
                "shape={:.2f}/{:.2f}, lat_slope={:.2f}, pl_min_p={:.2f}, linear={}",
                mode_str, spec_tree_min_m_, spec_tree_max_m_, spec_tree_greedy_temp_,
                spec_tree_sampled_scale_, spec_tree_sampled_cut_, spec_tree_lat_slope_,
                spec_tree_pl_min_prob_, spec_tree_force_linear_ ? 1 : 0);
        }
    }

    // Causal confidence-based verify width for B == 1 (lossless under Leviathan speculative
    // sampling: verifies draft j while prod_{i<j} q_i(d_i) * sum_x q_j(x)^2 >= tau).
    // Default 0.25/2 on TP>1 + DFlash2 (overrides via QWENGINE_SPEC_CONF="0" or "tau/kmin").
    if (rt_.options().tp_size > 1 && rt_.has_dflash()) {
        spec_conf_tau_  = 0.25;
        spec_conf_kmin_ = 2;
    }
    if (const char* env = std::getenv("QWENGINE_SPEC_CONF"); env != nullptr && env[0] != '\0') {
        char* end        = nullptr;
        const double tau = std::strtod(env, &end);
        const int kmin   = (end != nullptr && *end == '/') ? std::atoi(end + 1) : 2;
        if (tau > 0.0) {
            spec_conf_tau_  = tau;
            spec_conf_kmin_ = std::clamp(kmin, 1, static_cast<int>(k::kDflashDraftSlots));
        } else {
            spec_conf_tau_ = 0.0;
        }
    }
    if (spec_conf_tau_ > 0.0) {
        spdlog::info("BatchStepRunner B=1 causal spec conf: tau={:.3f}, kmin={}", spec_conf_tau_,
                     spec_conf_kmin_);
    }
}

int32_t BatchStepRunner::select_batch_bucket(int32_t actual_b) const {
    for (const int32_t b : kDefaultBatchBuckets) {
        if (b >= actual_b && b <= max_running_) return b;
    }
    return max_running_;
}

int32_t BatchStepRunner::draft_slots_for(int32_t B_bucket, int32_t T_bucket) const noexcept {
    if (!prune_dflash_slots_ || B_bucket <= 1 || T_bucket >= 8) {
        return k::kDflashDraftSlots;  // 7
    }
    return (T_bucket == 2) ? 1 : 3;
}

void BatchStepRunner::reset_slot(int32_t active_slot, const io::NgramHistory& history,
                                 cudaStream_t s) {
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range("BatchStepRunner::reset_slot: active_slot out of range");
    }
    cudaStream_t stream = s ? s : rt_.stream();
    if (slot_counts_dirty_[std::size_t(active_slot)]) {
        CUDA_CHECK(cudaMemsetAsync(
            slot_token_counts_dev_ + std::size_t(active_slot) * dims::kVocab, 0,
            sizeof(int32_t) * dims::kVocab, stream));
        slot_counts_dirty_[std::size_t(active_slot)] = false;
    }
    if (slot_draft_count_[std::size_t(active_slot)] > 0) {
        CUDA_CHECK(cudaMemsetAsync(
            slot_draft_dists_dev_ + std::size_t(active_slot) * kStepMaxTokens, 0,
            sizeof(k::DraftDistribution) * kStepMaxTokens, stream));
    }
    const int32_t hpair[2] = {history.prev1, history.prev2};
    CUDA_CHECK(cudaMemcpyAsync(rt_.state().ple_history_slot(active_slot), hpair, sizeof(hpair),
                               cudaMemcpyHostToDevice, stream));
    slot_drafts_[std::size_t(active_slot)].fill(0);
    slot_draft_conf_[std::size_t(active_slot)].fill(1.0f);
    slot_draft_expected_[std::size_t(active_slot)].fill(1.0f);
    slot_draft_count_[std::size_t(active_slot)] = 0;
    slot_has_tree_[std::size_t(active_slot)]    = false;
    slot_ple_history_[std::size_t(active_slot)] = history;
}

int32_t* BatchStepRunner::restore_penalties(int32_t slot, std::span<const int32_t> history,
                                            cudaStream_t stream) {
    if (history.empty()) return nullptr;
    std::vector<int32_t> counts(dims::kVocab);
    for (auto tok : history) ++counts.at(static_cast<std::size_t>(tok));
    auto* dest = slot_token_counts_dev_ + std::size_t(slot) * dims::kVocab;
    CUDA_CHECK(cudaMemcpyAsync(dest, counts.data(), counts.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slot_counts_dirty_[std::size_t(slot)] = true;
    return dest;
}

void BatchStepRunner::draft_after_prefill(int32_t active_slot, int32_t first_token,
                                          int32_t prompt_len, const k::SamplingConfig& sampling,
                                          cudaStream_t s) {
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range("BatchStepRunner::draft_after_prefill: active_slot out of range");
    }
    cudaStream_t stream     = s ? s : rt_.stream();
    const bool use_pen      = has_penalties(sampling);
    auto* d_init            = static_cast<DraftInitScratch*>(draft_init_dev_);
    DraftInitScratch h_init{};
    h_init.anchor           = first_token;
    h_init.pos0             = prompt_len;
    h_init.seq              = rt_.next_seq();
    h_init.active_slot      = active_slot;
    h_init.cfg              = sampling;
    h_init.cfg.token_counts = use_pen ? (slot_token_counts_dev_ + std::size_t(active_slot) * dims::kVocab)
                                      : nullptr;
    if (use_pen) {
        slot_counts_dirty_[std::size_t(active_slot)] = true;
    }
    if (!use_pen && !rt_.has_dflash()) {
        slot_draft_count_[std::size_t(active_slot)] = 0;
        slot_has_tree_[std::size_t(active_slot)]    = false;
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_init, &h_init, sizeof(h_init), cudaMemcpyHostToDevice, stream));
    if (use_pen) {
        k::increment_token_counts(&d_init->anchor, 1, h_init.cfg.token_counts, stream);
    }

    if (!rt_.has_dflash()) {
        slot_draft_count_[std::size_t(active_slot)] = 0;
        slot_has_tree_[std::size_t(active_slot)]    = false;
        return;
    }

    if (k::spec_tree_should_dispatch(spec_tree_mode_, sampling.temperature, false, 0)) {
        rt_.forward().dflash_draft_tree(
            &d_init->active_slot, &d_init->anchor, &d_init->pos0, nullptr, &d_init->seq,
            &d_init->cfg, spec_tree_max_m_, spec_tree_greedy_temp_, spec_tree_sampled_scale_,
            spec_tree_sampled_cut_, &tree_out_dev_->next_tree, tmp_tree_dists_dev_,
            tree_out_dev_->next_spine_drafts, rt_.options().dflash_use_draft_head, stream);
        step_scatter_slot_tree_dists(&d_init->active_slot, nullptr, &tree_out_dev_->next_tree,
                                     tmp_tree_dists_dev_, slot_tree_dists_dev_,
                                     slot_draft_dists_dev_, stream);
        CUDA_CHECK(cudaMemcpyAsync(&slot_tree_[std::size_t(active_slot)], &tree_out_dev_->next_tree,
                                   sizeof(k::SpecTreeDesc), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(slot_drafts_[std::size_t(active_slot)].data(),
                                   tree_out_dev_->next_spine_drafts,
                                   sizeof(int32_t) * k::kDflashDraftSlots, cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        slot_draft_conf_[std::size_t(active_slot)].fill(1.0f);
        slot_draft_expected_[std::size_t(active_slot)].fill(1.0f);
        slot_draft_count_[std::size_t(active_slot)] = std::clamp<int32_t>(
            slot_tree_[std::size_t(active_slot)].linear_depth, 0, k::kDflashDraftSlots);
        slot_has_tree_[std::size_t(active_slot)] = true;
        return;
    }

    k::DraftDistribution* slot_dists =
        slot_draft_dists_dev_ + std::size_t(active_slot) * kStepMaxTokens;
    rt_.forward().dflash_draft_block(&d_init->anchor, &d_init->pos0, nullptr, &d_init->seq,
                                     &d_init->cfg, d_init->drafts, slot_dists,
                                     rt_.options().dflash_use_draft_head, stream, active_slot);
    step_draft_confidence_raw(slot_dists, d_init->drafts, d_init->draft_conf,
                              d_init->draft_conf_expected, k::kDflashDraftSlots, stream);
    CUDA_CHECK(cudaMemcpyAsync(slot_drafts_[std::size_t(active_slot)].data(), d_init->drafts,
                               sizeof(int32_t) * k::kDflashDraftSlots, cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_draft_conf_[std::size_t(active_slot)].data(),
                               d_init->draft_conf, sizeof(float) * k::kDflashDraftSlots,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(slot_draft_expected_[std::size_t(active_slot)].data(),
                               d_init->draft_conf_expected, sizeof(float) * k::kDflashDraftSlots,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slot_draft_count_[std::size_t(active_slot)] = k::kDflashDraftSlots;
    slot_has_tree_[std::size_t(active_slot)]    = false;
}

void BatchStepRunner::draft_after_prefill_batch(std::span<const PrefillDraftItem> items,
                                                cudaStream_t s) {
    if (items.empty()) return;
    if (items.size() == 1u && rt_.has_dflash() && items[0].enable_dflash &&
        k::spec_tree_should_dispatch(spec_tree_mode_, items[0].sampling.temperature, false, 0)) {
        draft_after_prefill(items[0].active_slot, items[0].first_token, items[0].prompt_len,
                            items[0].sampling, s);
        return;
    }
    const int32_t K = static_cast<int32_t>(items.size());
    if (K > max_running_) {
        throw std::invalid_argument("BatchStepRunner::draft_after_prefill_batch: K > max_running");
    }
    cudaStream_t stream = s ? s : rt_.stream();
    auto* d_batch       = static_cast<BatchDraftInitScratch*>(draft_init_batch_dev_);
    BatchDraftInitScratch h_batch{};
    bool any_dflash = false;
    bool any_pen    = false;

    for (int32_t i = 0; i < K; ++i) {
        const auto& it = items[std::size_t(i)];
        if (it.active_slot < 0 || it.active_slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::draft_after_prefill_batch: slot out of range");
        }
        const bool use_pen        = has_penalties(it.sampling);
        h_batch.active_slots[i]   = it.active_slot;
        h_batch.anchor[i]         = it.first_token;
        h_batch.pos0[i]           = it.prompt_len;
        h_batch.enable_dflash[i]  = (rt_.has_dflash() && it.enable_dflash) ? 1 : 0;
        h_batch.seq[i]            = rt_.next_seq();
        h_batch.cfgs[i]           = it.sampling;
        h_batch.cfgs[i].token_counts =
            use_pen ? (slot_token_counts_dev_ + std::size_t(it.active_slot) * dims::kVocab)
                    : nullptr;
        if (use_pen) {
            slot_counts_dirty_[std::size_t(it.active_slot)] = true;
            any_pen                                         = true;
        }
        if (h_batch.enable_dflash[i] != 0) any_dflash = true;
    }

    if (!any_pen && !any_dflash) {
        for (const auto& it : items) {
            slot_draft_count_[std::size_t(it.active_slot)] = 0;
        }
        return;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_batch, &h_batch, sizeof(h_batch), cudaMemcpyHostToDevice, stream));
    if (any_pen) {
        for (int32_t i = 0; i < K; ++i) {
            if (h_batch.cfgs[i].token_counts != nullptr) {
                k::increment_token_counts(&d_batch->anchor[i], 1, h_batch.cfgs[i].token_counts,
                                          stream);
            }
        }
    }

    if (!any_dflash) {
        for (const auto& it : items) {
            slot_draft_count_[std::size_t(it.active_slot)] = 0;
        }
        return;
    }

    const int32_t d_slots = k::kDflashDraftSlots;
    rt_.forward().batched_dflash_draft(K, d_batch->active_slots, d_batch->anchor, d_batch->pos0,
                                       nullptr, d_batch->seq, d_batch->cfgs, d_batch->drafts,
                                       batch_draft_dists_dev_, rt_.options().dflash_use_draft_head,
                                       stream, d_slots);
    step_scatter_slot_drafts(K, d_batch->active_slots, d_batch->enable_dflash,
                             batch_draft_dists_dev_, slot_draft_dists_dev_, stream);

    std::array<int32_t, kMaxBatchSeqs * k::kDflashDraftSlots> h_drafts{};
    CUDA_CHECK(cudaMemcpyAsync(h_drafts.data(), d_batch->drafts,
                               sizeof(int32_t) * std::size_t(K) * k::kDflashDraftSlots,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int32_t i = 0; i < K; ++i) {
        const int32_t slot = items[std::size_t(i)].active_slot;
        slot_draft_conf_[std::size_t(slot)].fill(1.0f);
        slot_draft_expected_[std::size_t(slot)].fill(1.0f);
        slot_has_tree_[std::size_t(slot)] = false;
        if (h_batch.enable_dflash[i] != 0) {
            std::memcpy(slot_drafts_[std::size_t(slot)].data(),
                        h_drafts.data() + std::size_t(i) * k::kDflashDraftSlots,
                        sizeof(int32_t) * k::kDflashDraftSlots);
            slot_draft_count_[std::size_t(slot)] = d_slots;
        } else {
            slot_draft_count_[std::size_t(slot)] = 0;
        }
    }
}

void BatchStepRunner::reset_graphs() {
    graphs_.clear();
    tree_graphs_.clear();
}

int32_t BatchStepRunner::select_tree_bucket(const k::SpecTreeDesc& tree) const noexcept {
    // Empirically measured B=1 real-text step latency relative to M=8 (17.5 ms) on 2x DGX Spark:
    // reflects unique-expert LPDDR5X scaling (M=4 ~13.8ms, M=8 ~17.5ms, M=12 ~22.5ms, M=16 ~25.5ms).
    static constexpr float kLatRel[k::kSpecTreeMaxNodes + 1] = {
        1.000f,
        0.634f, 0.686f, 0.737f, 0.789f, 0.846f, 0.897f, 0.949f, 1.000f,
        1.074f, 1.143f, 1.214f, 1.286f, 1.331f, 1.374f, 1.417f, 1.457f,
    };
    static constexpr int32_t kBuckets[] = {3, 4, 5, 6, 7, 8, 10, 12, 16};
    const int32_t min_m = spec_tree_min_m_;
    const int32_t max_m = std::min<int32_t>(spec_tree_max_m_, k::kSpecTreeMaxNodes);
    if (min_m >= max_m) return max_m;

    int32_t best_m   = min_m;
    float best_score = -1.0f;
    for (const int32_t m : kBuckets) {
        if (m < min_m || m > max_m) continue;
        const int32_t idx = std::min<int32_t>(m, tree.num_nodes) - 1;
        const float gain  = (idx >= 0) ? tree.expected_gain[idx] : 0.0f;
        const float rel   = 1.0f + spec_tree_lat_slope_ * (kLatRel[m] - 1.0f);
        const float score = (1.0f + gain) / std::max(0.25f, rel);
        if (score > best_score) {
            best_score = score;
            best_m     = m;
        }
    }
    return best_m;
}

void BatchStepRunner::warmup_graph_pairs(std::span<const std::pair<int32_t, int32_t>> pairs) {
    if (!use_graphs_ || pairs.empty()) return;
    cudaStream_t s   = rt_.stream();
    const bool df_en = rt_.has_dflash();
    for (const auto& [B, T] : pairs) {
        if (B < 1 || B > max_running_) continue;
        if (B > 1 && T != 1 && T != 2 && T != 4 && T != 8) continue;
        if (T < 1 || T > kStepMaxTokens) continue;
        if (T > 1 && !df_en) continue;
        const GraphKey key{B, T, df_en ? 1 : 0};
        if (graphs_.count(key)) continue;
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue_batch_step(B, T, df_en, s); });
        auto g = std::make_unique<DecodeGraphExecutable>();
        g->instantiate(def);
        g->upload(s);
        graphs_.emplace(key, std::move(g));
    }
    if (spec_tree_enabled() && df_en) {
        for (const int32_t M : {3, 4, 5, 6, 7, 8, 10, 12, 16}) {
            if (M < spec_tree_min_m_ || M > spec_tree_max_m_) continue;
            const TreeGraphKey tkey{M, 1};
            if (tree_graphs_.count(tkey)) continue;
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_tree_step(M, true, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            tree_graphs_.emplace(tkey, std::move(g));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void BatchStepRunner::warmup_graphs(std::span<const int32_t> batch_buckets,
                                    std::span<const int32_t> width_buckets) {
    if (!use_graphs_) return;
    std::vector<int32_t> bs;
    if (batch_buckets.empty()) {
        for (const int32_t b : kDefaultBatchBuckets) {
            if (b <= max_running_) bs.push_back(b);
        }
        if (bs.empty() || bs.back() != max_running_) bs.push_back(max_running_);
    } else {
        for (const int32_t b : batch_buckets) {
            if (b >= 1 && b <= max_running_) bs.push_back(b);
        }
    }
    std::vector<int32_t> ts;
    if (width_buckets.empty()) {
        if (rt_.has_dflash()) {
            ts = {1, 4, 8};
        } else {
            ts = {1};
        }
    } else {
        ts.assign(width_buckets.begin(), width_buckets.end());
    }

    cudaStream_t s = rt_.stream();
    for (const int32_t B : bs) {
        std::vector<int32_t> b_ts = ts;
        if (B == 1 && spec_conf_tau_ > 0.0 && rt_.has_dflash()) {
            b_ts = {1, 2, 3, 4, 5, 6, 7, 8};
        }
        for (const int32_t T : b_ts) {
            if (B > 1 && T != 1 && T != 2 && T != 4 && T != 8) continue;
            if (T < 1 || T > kStepMaxTokens) continue;
            const bool df_en = rt_.has_dflash();
            const GraphKey key{B, T, df_en ? 1 : 0};
            if (graphs_.count(key)) continue;
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_batch_step(B, T, df_en, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            graphs_.emplace(key, std::move(g));
        }
    }
    if (spec_tree_enabled() && rt_.has_dflash()) {
        for (const int32_t M : {3, 4, 5, 6, 7, 8, 10, 12, 16}) {
            if (M < spec_tree_min_m_ || M > spec_tree_max_m_) continue;
            const TreeGraphKey tkey{M, 1};
            if (tree_graphs_.count(tkey)) continue;
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_tree_step(M, true, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            tree_graphs_.emplace(tkey, std::move(g));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void BatchStepRunner::enqueue_batch_step(int32_t B_bucket, int32_t T_bucket, bool dflash_en,
                                         cudaStream_t s) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    const int32_t M = B_bucket * T_bucket;

    step_copy_batch_in(in_dev_, in_mapped_, B_bucket, T_bucket, s);
    step_batch_prep(in_dev_, B_bucket, T_bucket, slot_token_counts_dev_, st.block_tables_dev(),
                    st.max_pages_per_seq(), seq_cfgs_dev_, row_cfgs_dev_, batch_block_tables_dev_,
                    s);

    BatchStepIo bio;
    bio.B                 = B_bucket;
    bio.T_per_seq         = T_bucket;
    bio.tokens            = in_dev_->tokens;
    bio.positions         = in_dev_->positions;
    bio.active_slots      = in_dev_->active_slots;
    bio.block_tables      = batch_block_tables_dev_;
    bio.max_pages_per_seq = st.max_pages_per_seq();
    bio.ple_history_dev   = st.ple_history_dev();
    bio.rope_deltas       = in_dev_->rope_deltas;
    bio.ple_rows          = rt_.ple_in_vram() ? nullptr : rt_.ple_staging_device();
    bio.is_verify         = (T_bucket > 1);
    bio.capture_dflash    = dflash_en && rt_.has_dflash();

    fwd.batched_step(bio, s);

    // Exact Top-20 extraction + optional TP=2 RDMA exchange (slot 80) + batched verification.
    const int32_t v_local = dims::kVocab / rt_.tp_size();
    const int32_t v_off   = rt_.tp_rank() * v_local;
    constexpr int32_t kK  = 20;
    k::head_local_topk_batched(ws.logits, M, v_local, v_off, kK, row_cfgs_dev_, nullptr,
                               ws.local_topk, s, in_dev_->drafts, T_bucket);
    if (rt_.tp_size() > 1) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), 80u,
                                       reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                                       reinterpret_cast<comm::TopKPair*>(ws.peer_topk), M, kK);
    }
    step_batched_verify_accept(ws.local_topk, rt_.tp_size() > 1 ? ws.peer_topk : nullptr, B_bucket,
                               T_bucket, kK, in_dev_, seq_cfgs_dev_, out_dev_,
                               slot_draft_dists_dev_, st.ple_history_dev(), eos_token_, s);

    if (T_bucket > 1) {
        const cudaStream_t bg = (dflash_en && rt_.has_dflash()) ? fwd.fork_background(s) : nullptr;
        const cudaStream_t fs = bg ? bg : s;
        const int32_t fold_ctas =
            bg ? ((B_bucket == 1) ? bg_fold_ctas_b1_ : bg_fold_ctas_batch_) : 0;
        k::gdn_fold_batched(st.gdn_pool(0), st.gdn_records(0), B_bucket, T_bucket,
                            in_dev_->active_slots, out_dev_->licensed_count, fs, fold_ctas);
        k::ple_fold_batched(st.ple_conv_state_pool(), ws.c_record, in_dev_->active_slots,
                            out_dev_->licensed_count, B_bucket, T_bucket, fs, T_bucket);
    }

    const bool run_dflash = dflash_en && rt_.has_dflash();
    if (run_dflash) {
        const int32_t d_slots = draft_slots_for(B_bucket, T_bucket);
        fwd.batched_dflash_context_materialize(B_bucket, T_bucket, in_dev_->active_slots,
                                               in_dev_->pos0, out_dev_->licensed_count, s);
        fwd.batched_dflash_draft(B_bucket, in_dev_->active_slots, out_dev_->anchor, in_dev_->pos0,
                                 out_dev_->licensed_count, in_dev_->seq_steps, seq_cfgs_dev_,
                                 out_dev_->next_drafts, batch_draft_dists_dev_,
                                 rt_.options().dflash_use_draft_head, s, d_slots);
        step_scatter_slot_drafts(B_bucket, in_dev_->active_slots, in_dev_->enable_dflash,
                                 batch_draft_dists_dev_, slot_draft_dists_dev_, s, out_dev_);
    }

    fwd.join_background(s);
    step_copy_batch_out(out_mapped_, out_dev_, B_bucket, T_bucket, run_dflash, s);
}

void BatchStepRunner::enqueue_tree_step(int32_t M_bucket, bool dflash_en, cudaStream_t s) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();

    step_copy(tree_in_dev_, tree_in_mapped_, sizeof(TreeStepInDev), s);
    step_tree_prep(tree_in_dev_, slot_token_counts_dev_, st.block_tables_dev(),
                   st.max_pages_per_seq(), seq_cfgs_dev_, batch_block_tables_dev_, s);

    TreeStepIo tio;
    tio.M               = M_bucket;
    tio.tree            = &tree_in_dev_->tree;
    tio.tokens          = tree_in_dev_->tree.tokens;
    tio.positions       = tree_in_dev_->positions;
    tio.block_table     = batch_block_tables_dev_;
    tio.ple_history_dev = st.ple_history_dev();
    tio.rope_delta_dev  = &tree_in_dev_->rope_delta;
    tio.ple_rows        = rt_.ple_in_vram() ? nullptr : rt_.ple_staging_device();
    tio.capture_dflash  = dflash_en && rt_.has_dflash();

    fwd.tree_step(tio, s);

    const int32_t v_local = dims::kVocab / rt_.tp_size();
    const int32_t v_off   = rt_.tp_rank() * v_local;
    constexpr int32_t kK  = 20;
    k::head_local_topk_tree(ws.logits, M_bucket, v_local, v_off, kK, seq_cfgs_dev_,
                            &tree_in_dev_->tree, ws.local_topk, s);
    if (rt_.tp_size() > 1) {
        comm::launch_tp2_exchange_topk(s, rt_.comm()->device_handle(), 80u,
                                       reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                                       reinterpret_cast<comm::TopKPair*>(ws.peer_topk), M_bucket,
                                       kK);
    }
    step_tree_verify_accept(ws.local_topk, rt_.tp_size() > 1 ? ws.peer_topk : nullptr, kK,
                            tree_in_dev_, seq_cfgs_dev_, tree_out_dev_, slot_tree_dists_dev_,
                            st.ple_history_dev(), eos_token_, s);

    const bool run_dflash = dflash_en && rt_.has_dflash();
    const cudaStream_t bg = run_dflash ? fwd.fork_background(s) : nullptr;
    const cudaStream_t fs = bg ? bg : s;
    const int32_t fold_ctas = bg ? bg_fold_ctas_b1_ : 0;
    k::gdn_fold_tree(st.gdn_pool(0), st.gdn_records(0), &tree_out_dev_->commit, M_bucket, fs,
                     fold_ctas);
    k::ple_fold_tree(st.ple_conv_state_pool(), ws.c_record, &tree_out_dev_->commit, fs);
    fwd.qsa_tree_commit_all(&tree_out_dev_->commit, batch_block_tables_dev_, fs);

    if (run_dflash) {
        fwd.dflash_tree_context_materialize(&tree_in_dev_->tree.active_slot,
                                            &tree_in_dev_->tree.pos0, &tree_out_dev_->commit, s);
        fwd.dflash_draft_tree(&tree_in_dev_->tree.active_slot, &tree_out_dev_->anchor,
                              &tree_in_dev_->tree.pos0, &tree_out_dev_->licensed_count,
                              &tree_in_dev_->seq_step, seq_cfgs_dev_, spec_tree_max_m_,
                              spec_tree_greedy_temp_, spec_tree_sampled_scale_,
                              spec_tree_sampled_cut_, &tree_out_dev_->next_tree,
                              tmp_tree_dists_dev_, tree_out_dev_->next_spine_drafts,
                              rt_.options().dflash_use_draft_head, s);
        step_scatter_slot_tree_dists(&tree_in_dev_->tree.active_slot, &tree_in_dev_->enable_dflash,
                                     &tree_out_dev_->next_tree, tmp_tree_dists_dev_,
                                     slot_tree_dists_dev_, slot_draft_dists_dev_, s);
    }

    fwd.join_background(s);
    step_copy(tree_out_mapped_, tree_out_dev_, sizeof(TreeStepOutDev), s);
}

void BatchStepRunner::execute_tree_step(const BatchDecodeEntry& e, BatchDecodeOutput& out) {
    const int32_t slot = e.active_slot;
    cudaStream_t s     = rt_.stream();
    if (has_penalties(e.sampling)) {
        slot_counts_dirty_[std::size_t(slot)] = true;
    }

    // Obtain current SpecTreeDesc (upgrade linear drafts seamlessly if coming from B>1 batch).
    k::SpecTreeDesc tree;
    const bool greedy = !(e.sampling.temperature > 0.0f);
    if (slot_has_tree_[std::size_t(slot)] && !spec_tree_force_linear_) {
        tree           = slot_tree_[std::size_t(slot)];
        tree.tokens[0] = e.anchor;
    } else {
        const int32_t avail = std::min<int32_t>(slot_draft_count_[std::size_t(slot)],
                                                k::kDflashDraftSlots);
        tree = k::spec_tree_make_linear(e.anchor, slot_drafts_[std::size_t(slot)].data(), avail,
                                        greedy);
        if (!greedy && avail > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                slot_tree_dists_dev_ + std::size_t(slot) * k::kSpecTreeMaxNodes,
                slot_draft_dists_dev_ + std::size_t(slot) * kStepMaxTokens,
                sizeof(k::DraftDistribution) * std::size_t(avail), cudaMemcpyDeviceToDevice, s));
            for (int32_t i = 0; i < avail; ++i) tree.dist_slot[i] = static_cast<int8_t>(i);
        }
        for (int32_t i = 1; i < k::kSpecTreeMaxNodes; ++i) {
            tree.expected_gain[i] = float(std::min<int32_t>(i, avail)) * 0.65f;
        }
    }

    int32_t M_bucket = spec_tree_force_linear_ ? std::min<int32_t>(8, spec_tree_max_m_)
                                               : select_tree_bucket(tree);
    if (tree.num_nodes > M_bucket) {
        tree = k::spec_tree_truncate(tree, M_bucket);
    }

    // Dual-source hybrid speculation:
    //   1. High-confidence PromptLookup (pl_p >= 0.96, >= 4 toks): replace with a pure M<=8
    //      lookup chain (100% lossless via child_is_point_mass = 1, avoids M>8 latency cliff).
    //   2. Medium-confidence PromptLookup (pl_p >= pl_min_p): graft lookup branch into the tree.
    if (!spec_tree_force_linear_ && e.lookup_count > 0) {
        const float pl_p = std::exp(e.lookup_log_prob);
        if (e.lookup_confident && e.lookup_count >= 4) {
            const int32_t pl_len = std::min<int32_t>(
                e.lookup_count, std::min<int32_t>(k::kDflashDraftSlots, spec_tree_max_m_ - 1));
            tree     = k::spec_tree_make_linear(e.anchor, e.lookup_drafts, pl_len, true);
            M_bucket = std::clamp<int32_t>(tree.num_nodes, spec_tree_min_m_,
                                           std::min<int32_t>(8, spec_tree_max_m_));
        } else if (pl_p >= spec_tree_pl_min_prob_) {
            const int32_t graft_cap =
                (pl_p >= 0.75f) ? std::min<int32_t>(spec_tree_max_m_, k::kSpecTreeMaxNodes)
                                : std::min<int32_t>(8, spec_tree_max_m_);
            k::spec_tree_graft_lookup(tree, e.lookup_drafts, e.lookup_count, graft_cap);
            if (tree.num_nodes > M_bucket) {
                for (const int32_t bm : {3, 4, 5, 6, 7, 8, 10, 12, 16}) {
                    if (bm >= tree.num_nodes && bm <= spec_tree_max_m_) {
                        M_bucket = bm;
                        break;
                    }
                }
                if (tree.num_nodes > M_bucket) tree = k::spec_tree_truncate(tree, M_bucket);
            }
        }
    }

    tree.active_slot          = slot;
    tree.pos0                 = e.position;
    tree_in_host_->tree       = tree;
    tree_in_host_->forced_token  = e.forced_token;
    tree_in_host_->enable_dflash = e.enable_dflash ? 1 : 0;
    tree_in_host_->seq_step      = e.seq_step != 0 ? e.seq_step : rt_.next_seq();
    tree_in_host_->rope_delta    = e.rope_delta;
    tree_in_host_->cfg           = e.sampling;
    for (int32_t u = 0; u < k::kSpecTreeMaxNodes; ++u) {
        tree_in_host_->positions[u] = (u < tree.num_nodes) ? (e.position + tree.depth[u]) : -1;
    }

    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(M_bucket) * io::kNgramHeads);
    } else {
        const std::size_t row_bytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;
        uint8_t* ple_dst            = rt_.ple_staging_host();
        rt_.ple_store().gather_tree_tokens(tree.tokens, tree.parent, tree.num_nodes,
                                           slot_ple_history_[std::size_t(slot)], ple_dst);
        if (M_bucket > tree.num_nodes) {
            std::memset(ple_dst + std::size_t(tree.num_nodes) * row_bytes, 0,
                        std::size_t(M_bucket - tree.num_nodes) * row_bytes);
        }
    }

    const bool dflash_en = e.enable_dflash && rt_.has_dflash();
    const TreeGraphKey tkey{M_bucket, dflash_en ? 1 : 0};
    DecodeGraphExecutable* graph_ptr = nullptr;
    if (use_graphs_) {
        auto it = tree_graphs_.find(tkey);
        if (it == tree_graphs_.end()) {
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_tree_step(M_bucket, dflash_en, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            it = tree_graphs_.emplace(tkey, std::move(g)).first;
        }
        graph_ptr = it->second.get();
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (graph_ptr != nullptr) {
        graph_ptr->launch(s);
    } else {
        enqueue_tree_step(M_bucket, dflash_en, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    out.active_slot     = slot;
    out.accepted_count  = tree_out_host_->licensed_count;
    out.drafts_accepted = tree_out_host_->accepted;
    out.seconds         = secs;
    if (out.accepted_count < 1 || out.accepted_count > k::kSpecTreeMaxDepth) {
        throw std::runtime_error("BatchStepRunner::execute_tree_step: invalid accepted_count");
    }
    std::memcpy(out.accepted_tokens, tree_out_host_->licensed,
                sizeof(int32_t) * std::size_t(out.accepted_count));

    if (dflash_en) {
        slot_tree_[std::size_t(slot)]     = tree_out_host_->next_tree;
        slot_has_tree_[std::size_t(slot)] = true;
        std::memcpy(slot_drafts_[std::size_t(slot)].data(), tree_out_host_->next_spine_drafts,
                    sizeof(int32_t) * k::kDflashDraftSlots);
        std::memcpy(out.next_drafts, tree_out_host_->next_spine_drafts,
                    sizeof(int32_t) * k::kDflashDraftSlots);
        slot_draft_conf_[std::size_t(slot)].fill(1.0f);
        slot_draft_expected_[std::size_t(slot)].fill(1.0f);
        const int32_t ld = std::clamp<int32_t>(tree_out_host_->next_tree.linear_depth, 0,
                                               k::kDflashDraftSlots);
        slot_draft_count_[std::size_t(slot)] = ld;
        out.next_draft_count                 = ld;
    } else {
        slot_has_tree_[std::size_t(slot)]    = false;
        slot_draft_count_[std::size_t(slot)] = 0;
        out.next_draft_count                 = 0;
    }

    int32_t committed_in[k::kSpecTreeMaxDepth];
    for (int32_t i = 0; i < out.accepted_count; ++i) {
        committed_in[i] = tree.tokens[tree_out_host_->commit.path[i]];
    }
    slot_ple_history_[std::size_t(slot)] = slot_ple_history_[std::size_t(slot)].advanced(
        committed_in, out.accepted_count, eos_token_);
}

void BatchStepRunner::execute_bucket(const std::vector<const BatchDecodeEntry*>& group,
                                     int32_t T_bucket, const std::vector<std::size_t>& orig_indices,
                                     std::vector<BatchDecodeOutput>& outputs) {
    const int32_t B_actual = static_cast<int32_t>(group.size());
    const int32_t B_bucket = select_batch_bucket(B_actual);
    bool any_dflash        = false;
    if (rt_.has_dflash()) {
        for (const auto* e : group) {
            if (e->enable_dflash) {
                any_dflash = true;
                break;
            }
        }
    }

    for (int32_t b = 0; b < B_actual; ++b) {
        const BatchDecodeEntry& e = *group[std::size_t(b)];
        const int32_t slot        = e.active_slot;
        if (slot < 0 || slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
        }
        in_host_->active_slots[b]  = slot;
        in_host_->pos0[b]          = e.position;
        in_host_->forced_tokens[b] = e.forced_token;
        in_host_->enable_dflash[b] = (any_dflash && e.enable_dflash) ? 1 : 0;
        in_host_->seq_steps[b]     = e.seq_step != 0 ? e.seq_step : rt_.next_seq();
        in_host_->rope_deltas[b]   = e.rope_delta;
        in_host_->cfgs[b]          = e.sampling;
        if (has_penalties(e.sampling)) {
            slot_counts_dirty_[std::size_t(slot)] = true;
        }

        const int32_t avail_drafts =
            (T_bucket > 1 && e.enable_dflash)
                ? std::min({slot_draft_count_[std::size_t(slot)],
                            std::max<int32_t>(0, e.spec_width - 1), T_bucket - 1})
                : 0;
        in_host_->draft_counts[b] = avail_drafts;
        in_host_->draft_kind[b]   = (avail_drafts > 0) ? 1 : 0;

        in_host_->tokens[b * T_bucket + 0]    = e.anchor;
        in_host_->positions[b * T_bucket + 0] = e.position;
        in_host_->drafts[b * T_bucket + 0]    = 0;
        for (int32_t j = 1; j < T_bucket; ++j) {
            const int32_t tok =
                (j <= avail_drafts) ? slot_drafts_[std::size_t(slot)][std::size_t(j - 1)] : e.anchor;
            in_host_->tokens[b * T_bucket + j]       = tok;
            in_host_->drafts[b * T_bucket + (j - 1)] = tok;
            in_host_->positions[b * T_bucket + j]    = e.position + j;
        }
        if (T_bucket > 1) {
            in_host_->drafts[b * T_bucket + (T_bucket - 1)] = 0;
        }
    }
    for (int32_t b = B_actual; b < B_bucket; ++b) {
        in_host_->active_slots[b]  = -1;
        in_host_->pos0[b]          = -1;
        in_host_->forced_tokens[b] = -1;
        in_host_->draft_counts[b]  = 0;
        in_host_->draft_kind[b]    = 0;
        in_host_->enable_dflash[b] = 0;
        in_host_->seq_steps[b]     = 0;
        in_host_->rope_deltas[b]   = 0;
        in_host_->cfgs[b]          = k::SamplingConfig{};
        for (int32_t j = 0; j < T_bucket; ++j) {
            in_host_->tokens[b * T_bucket + j]    = 0;
            in_host_->positions[b * T_bucket + j] = -1;
            in_host_->drafts[b * T_bucket + j]    = 0;
        }
    }

    cudaStream_t s = rt_.stream();
    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B_bucket) * T_bucket *
                                     io::kNgramHeads);
    } else {
        const std::size_t row_bytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;
        uint8_t* ple_dst            = rt_.ple_staging_host();
        for (int32_t b = 0; b < B_actual; ++b) {
            const int32_t slot = group[std::size_t(b)]->active_slot;
            rt_.ple_store().gather_tokens(in_host_->tokens + b * T_bucket, T_bucket,
                                          slot_ple_history_[std::size_t(slot)],
                                          ple_dst + std::size_t(b) * T_bucket * row_bytes);
        }
        if (B_bucket > B_actual) {
            std::memset(ple_dst + std::size_t(B_actual) * T_bucket * row_bytes, 0,
                        std::size_t(B_bucket - B_actual) * T_bucket * row_bytes);
        }
    }

    const GraphKey key{B_bucket, T_bucket, any_dflash ? 1 : 0};
    DecodeGraphExecutable* graph_ptr = nullptr;
    if (use_graphs_) {
        auto it = graphs_.find(key);
        if (it == graphs_.end()) {
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue_batch_step(B_bucket, T_bucket, any_dflash, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            it = graphs_.emplace(key, std::move(g)).first;
        }
        graph_ptr = it->second.get();
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (graph_ptr != nullptr) {
        graph_ptr->launch(s);
    } else {
        enqueue_batch_step(B_bucket, T_bucket, any_dflash, s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    for (int32_t b = 0; b < B_actual; ++b) {
        const BatchDecodeEntry& e = *group[std::size_t(b)];
        const int32_t slot        = e.active_slot;
        BatchDecodeOutput& out    = outputs[orig_indices[std::size_t(b)]];
        out.active_slot           = slot;
        out.accepted_count        = out_host_->licensed_count[b];
        out.drafts_accepted       = out_host_->accepted[b];
        out.seconds               = secs;
        if (out.accepted_count < 1 || out.accepted_count > T_bucket) {
            throw std::runtime_error("BatchStepRunner::step: invalid accepted_count");
        }
        std::memcpy(out.accepted_tokens, out_host_->licensed + b * T_bucket,
                    sizeof(int32_t) * std::size_t(out.accepted_count));

        if (any_dflash && e.enable_dflash) {
            const int32_t d_slots = draft_slots_for(B_bucket, T_bucket);
            const std::size_t off = std::size_t(b) * k::kDflashDraftSlots;
            const int32_t* nd     = out_host_->next_drafts + off;
            std::memcpy(slot_drafts_[std::size_t(slot)].data(), nd,
                        sizeof(int32_t) * k::kDflashDraftSlots);
            std::memcpy(slot_draft_conf_[std::size_t(slot)].data(), out_host_->draft_conf + off,
                        sizeof(float) * k::kDflashDraftSlots);
            std::memcpy(slot_draft_expected_[std::size_t(slot)].data(),
                        out_host_->draft_conf_expected + off,
                        sizeof(float) * k::kDflashDraftSlots);
            std::memcpy(out.next_drafts, nd, sizeof(int32_t) * k::kDflashDraftSlots);
            slot_draft_count_[std::size_t(slot)] = d_slots;
            slot_has_tree_[std::size_t(slot)]    = false;
            out.next_draft_count                 = d_slots;
        } else {
            slot_draft_conf_[std::size_t(slot)].fill(1.0f);
            slot_draft_expected_[std::size_t(slot)].fill(1.0f);
            slot_draft_count_[std::size_t(slot)] = 0;
            slot_has_tree_[std::size_t(slot)]    = false;
            out.next_draft_count                 = 0;
        }

        // Keep host PLE history mirrored for non-VRAM PLE fallback.
        int32_t committed_in[kStepMaxTokens];
        for (int32_t i = 0; i < out.accepted_count; ++i) {
            committed_in[i] = in_host_->tokens[b * T_bucket + i];
        }
        slot_ple_history_[std::size_t(slot)] = slot_ple_history_[std::size_t(slot)].advanced(
            committed_in, out.accepted_count, eos_token_);
    }
}

std::vector<BatchDecodeOutput> BatchStepRunner::step(std::span<const BatchDecodeEntry> entries) {
    if (entries.empty()) return {};
    if (static_cast<int32_t>(entries.size()) > max_running_) {
        throw std::invalid_argument("BatchStepRunner::step: batch exceeds max_running");
    }

    std::vector<BatchDecodeOutput> outputs(entries.size());
    const int32_t max_ctx = rt_.options().max_context;

    // B == 1 lossless dynamic speculative tree verification (QWENGINE_SPEC_TREE=0|auto|1):
    // Requires spec_width >= 8 so depth-7 tree paths stay strictly within remaining budget,
    // checkpoint boundaries, and max_context.
    if (entries.size() == 1u && spec_tree_enabled() && rt_.has_dflash()) {
        const auto& e      = entries[0];
        const int32_t slot = e.active_slot;
        if (slot < 0 || slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
        }
        const bool want_tree = k::spec_tree_should_dispatch(
            spec_tree_mode_, e.sampling.temperature, e.lookup_confident, e.lookup_count);
        const bool can_tree = want_tree && e.enable_dflash && e.forced_token < 0 &&
                              e.spec_width >= k::kSpecTreeMaxDepth &&
                              (slot_has_tree_[std::size_t(slot)] ||
                               slot_draft_count_[std::size_t(slot)] > 0) &&
                              (std::int64_t(e.position) + k::kSpecTreeMaxDepth <= max_ctx);
        if (can_tree) {
            execute_tree_step(e, outputs[0]);
            return outputs;
        }
    }

    // Fast path for B == 1 with causal confidence-based verify width (QWENGINE_SPEC_CONF):
    // chooses exact T_bucket in [kmin + 1 .. min(8, spec_width)] without padding to 8.
    if (entries.size() == 1u && spec_conf_tau_ > 0.0) {
        const auto& e      = entries[0];
        const int32_t slot = e.active_slot;
        if (slot < 0 || slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
        }
        const bool can_verify =
            rt_.has_dflash() && e.enable_dflash && e.spec_width > 1 &&
            slot_draft_count_[std::size_t(slot)] > 0 &&
            (std::int64_t(e.position) + e.spec_width <= max_ctx);
        if (can_verify && e.spec_width > 2) {
            const int32_t max_kd = std::min({slot_draft_count_[std::size_t(slot)],
                                             e.spec_width - 1,
                                             static_cast<int32_t>(k::kDflashDraftSlots)});
            const auto& conf = slot_draft_conf_[std::size_t(slot)];
            const auto& expc = slot_draft_expected_[std::size_t(slot)];
            double run = 1.0;
            int32_t k  = 0;
            while (k < max_kd && run * double(expc[std::size_t(k)]) >= spec_conf_tau_) {
                run *= double(conf[std::size_t(k)]);
                ++k;
            }
            const int32_t kd = std::min(max_kd, std::max(k, spec_conf_kmin_));
            const std::vector<const BatchDecodeEntry*> single{&e};
            const std::vector<std::size_t> idx{0u};
            execute_bucket(single, kd + 1, idx, outputs);
            return outputs;
        }
    }

    int32_t primary_T = 1;

    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e      = entries[i];
        const int32_t slot = e.active_slot;
        if (slot < 0 || slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
        }
        const int32_t req_T = (e.spec_width <= 2) ? 2 : (e.spec_width <= 4 ? 4 : 8);
        const bool can_verify =
            rt_.has_dflash() && e.enable_dflash && e.spec_width > 1 &&
            slot_draft_count_[std::size_t(slot)] > 0 &&
            (std::int64_t(e.position) + req_T <= max_ctx);
        if (!can_verify) continue;
        if (req_T > primary_T) primary_T = req_T;
    }

    // Coalesce all entries whose context window fits `primary_T` into ONE forward pass so mixed
    // tail/checkpoint spec_widths never trigger multiple 40-layer forward passes per step.
    std::vector<const BatchDecodeEntry*> g_main, g_fallback;
    std::vector<std::size_t> i_main, i_fallback;
    g_main.reserve(entries.size());
    i_main.reserve(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (primary_T == 1 || (std::int64_t(e.position) + primary_T <= max_ctx)) {
            g_main.push_back(&e);
            i_main.push_back(i);
        } else {
            g_fallback.push_back(&e);
            i_fallback.push_back(i);
        }
    }

    if (!g_main.empty()) execute_bucket(g_main, primary_T, i_main, outputs);
    if (!g_fallback.empty()) execute_bucket(g_fallback, 1, i_fallback, outputs);
    return outputs;
}

}  // namespace qwengine::model
