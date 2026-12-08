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
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <spdlog/spdlog.h>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

constexpr std::array<int32_t, 8> kDefaultBatchBuckets{1, 2, 4, 8, 12, 16, 24, 32};

struct alignas(16) DraftInitScratch {
    int32_t anchor;
    int32_t pos0;
    uint32_t seq;
    int32_t pad0;
    k::SamplingConfig cfg;
    int32_t drafts[k::kDflashDraftSlots];
    float draft_conf[k::kDflashDraftSlots];
    float draft_conf_expected[k::kDflashDraftSlots];
    int32_t pad1;
};

struct BatchDevLayout {
    std::size_t in, out, seq_cfgs, row_cfgs, block_tables, batch_dists, slot_dists, counts,
        draft_init, total;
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
    l.total = off;
    return l;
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
            bg_fold_ctas_ = std::max(16, sms / 2);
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

    host_      = MappedHostBuffer(align_up(sizeof(BatchStepInDev)) + sizeof(BatchStepOutDev));
    in_host_   = static_cast<BatchStepInDev*>(host_.data());
    out_host_  = reinterpret_cast<BatchStepOutDev*>(static_cast<unsigned char*>(host_.data()) +
                                                    align_up(sizeof(BatchStepInDev)));
    in_mapped_ = static_cast<const BatchStepInDev*>(host_.device_ptr());
    out_mapped_ = reinterpret_cast<BatchStepOutDev*>(
        static_cast<unsigned char*>(host_.device_ptr()) + align_up(sizeof(BatchStepInDev)));

    slot_drafts_.assign(std::size_t(max_running_), {});
    slot_draft_conf_.assign(std::size_t(max_running_), {});
    slot_draft_expected_.assign(std::size_t(max_running_), {});
    for (int32_t s = 0; s < max_running_; ++s) {
        slot_draft_conf_[std::size_t(s)].fill(1.0f);
        slot_draft_expected_[std::size_t(s)].fill(1.0f);
    }
    slot_draft_count_.assign(std::size_t(max_running_), 0);
    slot_ple_history_.assign(std::size_t(max_running_), io::NgramHistory::start(eos_token_));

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

void BatchStepRunner::reset_slot(int32_t active_slot, const io::NgramHistory& history,
                                 cudaStream_t s) {
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range("BatchStepRunner::reset_slot: active_slot out of range");
    }
    cudaStream_t stream = s ? s : rt_.stream();
    CUDA_CHECK(cudaMemsetAsync(
        slot_token_counts_dev_ + std::size_t(active_slot) * dims::kVocab, 0,
        sizeof(int32_t) * dims::kVocab, stream));
    CUDA_CHECK(cudaMemsetAsync(
        slot_draft_dists_dev_ + std::size_t(active_slot) * kStepMaxTokens, 0,
        sizeof(k::DraftDistribution) * kStepMaxTokens, stream));
    const int32_t hpair[2] = {history.prev1, history.prev2};
    CUDA_CHECK(cudaMemcpyAsync(rt_.state().ple_history_slot(active_slot), hpair, sizeof(hpair),
                               cudaMemcpyHostToDevice, stream));
    slot_drafts_[std::size_t(active_slot)].fill(0);
    slot_draft_conf_[std::size_t(active_slot)].fill(1.0f);
    slot_draft_expected_[std::size_t(active_slot)].fill(1.0f);
    slot_draft_count_[std::size_t(active_slot)] = 0;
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
    return dest;
}

void BatchStepRunner::draft_after_prefill(int32_t active_slot, int32_t first_token,
                                          int32_t prompt_len, const k::SamplingConfig& sampling,
                                          cudaStream_t s) {
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range("BatchStepRunner::draft_after_prefill: active_slot out of range");
    }
    cudaStream_t stream = s ? s : rt_.stream();
    auto* d_init        = static_cast<DraftInitScratch*>(draft_init_dev_);
    DraftInitScratch h_init{};
    h_init.anchor           = first_token;
    h_init.pos0             = prompt_len;
    h_init.seq              = rt_.next_seq();
    h_init.cfg              = sampling;
    h_init.cfg.token_counts = slot_token_counts_dev_ + std::size_t(active_slot) * dims::kVocab;
    CUDA_CHECK(cudaMemcpyAsync(d_init, &h_init, sizeof(h_init), cudaMemcpyHostToDevice, stream));
    k::increment_token_counts(&d_init->anchor, 1, h_init.cfg.token_counts, stream);

    if (!rt_.has_dflash()) {
        slot_draft_count_[std::size_t(active_slot)] = 0;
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
}

void BatchStepRunner::reset_graphs() { graphs_.clear(); }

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
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void BatchStepRunner::enqueue_batch_step(int32_t B_bucket, int32_t T_bucket, bool dflash_en,
                                         cudaStream_t s) {
    Forward& fwd   = rt_.forward();
    Workspace& ws  = rt_.ws();
    ModelState& st = rt_.state();
    const int32_t M = B_bucket * T_bucket;

    step_copy(in_dev_, in_mapped_, sizeof(BatchStepInDev), s);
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
        k::gdn_fold_batched(st.gdn_pool(0), st.gdn_records(0), B_bucket, T_bucket,
                            in_dev_->active_slots, out_dev_->licensed_count, fs,
                            bg ? bg_fold_ctas_ : 0);
        k::ple_fold_batched(st.ple_conv_state_pool(), ws.c_record, in_dev_->active_slots,
                            out_dev_->licensed_count, B_bucket, T_bucket, fs, T_bucket);
    }

    if (dflash_en && rt_.has_dflash()) {
        fwd.batched_dflash_context_materialize(B_bucket, T_bucket, in_dev_->active_slots,
                                               in_dev_->pos0, out_dev_->licensed_count, s);
        fwd.batched_dflash_draft(B_bucket, in_dev_->active_slots, out_dev_->anchor, in_dev_->pos0,
                                 out_dev_->licensed_count, in_dev_->seq_steps, seq_cfgs_dev_,
                                 out_dev_->next_drafts, batch_draft_dists_dev_,
                                 rt_.options().dflash_use_draft_head, s);
        step_scatter_slot_drafts(B_bucket, in_dev_->active_slots, in_dev_->enable_dflash,
                                 batch_draft_dists_dev_, slot_draft_dists_dev_, s, out_dev_);
    }

    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_, sizeof(BatchStepOutDev), s);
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

    std::memset(in_host_, 0, sizeof(BatchStepInDev));
    for (int32_t b = 0; b < B_bucket; ++b) {
        in_host_->active_slots[b] = -1;
        in_host_->pos0[b]         = -1;
        for (int32_t j = 0; j < T_bucket; ++j) {
            in_host_->positions[b * T_bucket + j] = -1;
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

        const int32_t avail_drafts =
            (T_bucket > 1)
                ? std::min({slot_draft_count_[std::size_t(slot)],
                            std::max<int32_t>(0, e.spec_width - 1), T_bucket - 1})
                : 0;
        in_host_->draft_counts[b] = avail_drafts;
        in_host_->draft_kind[b]   = (avail_drafts > 0) ? 1 : 0;

        in_host_->tokens[b * T_bucket + 0]    = e.anchor;
        in_host_->positions[b * T_bucket + 0] = e.position;
        for (int32_t j = 1; j < T_bucket; ++j) {
            const int32_t tok =
                (j <= avail_drafts) ? slot_drafts_[std::size_t(slot)][std::size_t(j - 1)] : e.anchor;
            in_host_->tokens[b * T_bucket + j]       = tok;
            in_host_->drafts[b * T_bucket + (j - 1)] = tok;
            in_host_->positions[b * T_bucket + j]    = e.position + j;
        }
    }

    cudaStream_t s = rt_.stream();
    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(B_bucket) * T_bucket *
                                     io::kNgramHeads);
    } else {
        const std::size_t row_bytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;
        uint8_t* ple_dst            = rt_.ple_staging_host();
        std::memset(ple_dst, 0, std::size_t(B_bucket) * std::size_t(T_bucket) * row_bytes);
        for (int32_t b = 0; b < B_actual; ++b) {
            const int32_t slot = group[std::size_t(b)]->active_slot;
            rt_.ple_store().gather_tokens(in_host_->tokens + b * T_bucket, T_bucket,
                                          slot_ple_history_[std::size_t(slot)],
                                          ple_dst + std::size_t(b) * T_bucket * row_bytes);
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
            slot_draft_count_[std::size_t(slot)] = k::kDflashDraftSlots;
            out.next_draft_count                 = k::kDflashDraftSlots;
        } else {
            slot_draft_conf_[std::size_t(slot)].fill(1.0f);
            slot_draft_expected_[std::size_t(slot)].fill(1.0f);
            slot_draft_count_[std::size_t(slot)] = 0;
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
            (e.position + e.spec_width <= rt_.options().max_context);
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

    std::vector<const BatchDecodeEntry*> g8, g4, g2, g1;
    std::vector<std::size_t> i8, i4, i2, i1;

    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const int32_t slot = e.active_slot;
        if (slot < 0 || slot >= max_running_) {
            throw std::out_of_range("BatchStepRunner::step: active_slot out of range");
        }
        const bool can_verify =
            rt_.has_dflash() && e.enable_dflash && e.spec_width > 1 &&
            slot_draft_count_[std::size_t(slot)] > 0 &&
            (std::int64_t(e.position) + (e.spec_width <= 2 ? 2 : e.spec_width <= 4 ? 4 : 8) <=
             rt_.options().max_context);
        if (!can_verify) {
            g1.push_back(&e);
            i1.push_back(i);
        } else if (e.spec_width <= 2) {
            g2.push_back(&e);
            i2.push_back(i);
        } else if (e.spec_width <= 4) {
            g4.push_back(&e);
            i4.push_back(i);
        } else {
            g8.push_back(&e);
            i8.push_back(i);
        }
    }

    if (!g8.empty()) execute_bucket(g8, 8, i8, outputs);
    if (!g4.empty()) execute_bucket(g4, 4, i4, outputs);
    if (!g2.empty()) execute_bucket(g2, 2, i2, outputs);
    if (!g1.empty()) execute_bucket(g1, 1, i1, outputs);
    return outputs;
}

}  // namespace qwengine::model
