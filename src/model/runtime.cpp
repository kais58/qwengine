#include "model/runtime.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "model/step_kernels.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab    = 32768;
constexpr int32_t kMaxPackedPrefillSeqs = 32;

struct alignas(16) PrefillSampleScratch {
    kernels::SamplingConfig cfg;
    uint64_t step_counter;
    int32_t token_out;
    int32_t pad[3];
};

struct alignas(16) PrefillBatchSampleScratch {
    kernels::SamplingConfig cfgs[kMaxPackedPrefillSeqs];
    uint64_t seeds[kMaxPackedPrefillSeqs];
    uint64_t step_counters[kMaxPackedPrefillSeqs];
    int32_t last_positions[kMaxPackedPrefillSeqs];
    int32_t tokens_out[kMaxPackedPrefillSeqs];
    int32_t mask_row_idx[kMaxPackedPrefillSeqs];
};

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : ModelRuntime() {
    options_ = options;
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.tp_size != 1 && options_.tp_size != 2) {
        throw std::invalid_argument("tp_size must be 1 or 2");
    }
    if (options_.tp_rank < 0 || options_.tp_rank >= options_.tp_size) {
        throw std::invalid_argument("tp_rank out of range for tp_size");
    }
    if (options_.max_running < 1 || options_.max_running > 64) {
        throw std::invalid_argument("max_running must be in [1, 64]");
    }
    const int32_t min_decode_rows =
        options_.max_running > 1 ? options_.max_running * dims::kMaxStepTokens : 16;
    if (options_.logit_rows < min_decode_rows) options_.logit_rows = min_decode_rows;

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_, cudaStreamNonBlocking, least_prio));
    const int aux_prio = std::min(least_prio, greatest_prio + 1);
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio));

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash || options_.tp_size > 1) options_.mtp = false;
    if (options_.tp_size > 1 && has_dflash) options_.dflash_use_draft_head = true;

    try {
        if (options_.tp_size > 1) {
            comm::TpConfig tpc;
            tpc.rank        = options_.tp_rank;
            tpc.world_size  = options_.tp_size;
            tpc.master_addr = options_.tp_master_addr;
            tpc.master_port = options_.tp_master_port;
            tpc.rail_a_dev  = options_.tp_rail_a;
            tpc.rail_b_dev  = options_.tp_rail_b;
            tpc.gid_index   = options_.tp_gid_index;
            comm_           = std::make_unique<comm::RdmaTransport>(tpc);
        }

        SafetensorsModel sf(options_.model_dir);
        WeightsOptions wopt;
        wopt.dense_bf16       = options_.dense_bf16;
        wopt.load_mtp_experts = options_.mtp;
        wopt.read_threads     = options_.read_threads;
        wopt.tp_size          = options_.tp_size;
        wopt.tp_rank          = options_.tp_rank;
        weights_              = ModelWeights::load(sf, stream_, wopt);

        if (options_.enable_vision) {
            vision_encoder_ = VisionEncoder::try_load(sf, stream_);
        }

        if (has_dflash) {
            dflash_weights_ =
                DFlashWeights::load(options_.dflash_dir, stream_, options_.dense_bf16);
        }

        if (!options_.loop_dir.empty() && options_.loop_depth != 1) {
            LoopLoadOptions lopt;
            lopt.depth_override        = options_.loop_depth;
            lopt.cd_omega_override     = options_.loop_cd_omega;
            lopt.cd_ref_first_override = options_.loop_cd_ref_first;
            loop_weights_              = LoopWeights::load(options_.loop_dir, stream_, lopt);
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 8192 * sizeof(int32_t) || bytes == 16384 * sizeof(int32_t) ||
                        bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // On TP=2, 49152 draft rows (96 MiB FP8) + 512-token prompt supplement gave the
                // highest acceptance and tok/s across c=1..24 in matched Spark sweeps; TP=1 stays
                // at 32768 (64 MiB) + 512 supplement. Override via QWENGINE_DRAFT_VOCAB.
                int32_t draft_vocab_size =
                    (options_.tp_size > 1 && has_dflash) ? 49152 : kDefaultDraftVocab;
                const char* env          = std::getenv("QWENGINE_DRAFT_VOCAB");
                if (!env && has_dflash) env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB");
                if (env) {
                    const int v = std::atoi(env);
                    if (v == 8192 || v == 16384 || v == 32768 || v == 49152) draft_vocab_size = v;
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            weights_.build_draft_head(vocab, stream_, sf);
            if (has_dflash) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                dflash_supp_stamp_.assign(dims::kVocab, 0);
                dflash_supp_epoch_ = 1;
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden / double(1 << 20),
                         has_dflash ? " + 512-token prompt supplement" : "");
        }

        const int32_t eos =
            config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
        ple_store_ = std::make_unique<io::PleStore>(sf, eos);

        StateOptions sopt;
        sopt.max_context      = options_.max_context;
        sopt.kv_format        = options_.kv;
        sopt.has_mtp          = options_.mtp;
        sopt.has_dflash       = has_dflash;
        sopt.loop_passes      = loop_weights_.num_passes();
        sopt.loop_core_start  = loop_weights_.core_start();
        sopt.loop_core_end    = loop_weights_.core_end();
        sopt.tp_size          = options_.tp_size;
        sopt.max_running      = options_.max_running;
        sopt.kv_pages         = options_.kv_pages;
        sopt.gdn_ckpt_slots   = options_.gdn_ckpt_slots;
        sopt.dflash_tip_slots = options_.dflash_tip_slots;
        state_                = std::make_unique<ModelState>(sopt);

        WorkspaceOptions wsopt;
        wsopt.max_tokens        = options_.prefill_chunk;
        wsopt.logit_rows        = options_.logit_rows;
        wsopt.max_blocks        = (state_->capacity() + 3) / 4;
        wsopt.dense_bf16        = options_.dense_bf16;
        wsopt.has_dflash        = has_dflash;
        wsopt.has_loop          = loop_weights_.loaded();
        wsopt.loop_rank         = std::max(loop_weights_.config().entry_rank,
                                           loop_weights_.config().mixer_rank);
        wsopt.tp_size           = options_.tp_size;
        wsopt.max_running       = options_.max_running;
        wsopt.max_decode_tokens = min_decode_rows;
        wsopt.kv_format         = options_.kv;
        workspace_              = std::make_unique<WorkspaceBuffer>(wsopt);

        cublas_ = std::make_unique<kernels::CublasLtContext>();

        int force_ple_vram = -1;
        if (const char* env = std::getenv("QWENGINE_PLE_VRAM")) {
            if (std::strcmp(env, "0") == 0) force_ple_vram = 0;
            else if (std::strcmp(env, "1") == 0) force_ple_vram = 1;
        }
        std::size_t free_vram = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const std::uint64_t ple_total_bytes = ple_store_->table_bytes();
        const bool load_ple_vram =
            (force_ple_vram == 1) ||
            (force_ple_vram != 0 && free_vram >= ple_total_bytes + (2ULL << 30));

        for (auto& ev : stage_done_) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        }
        if (load_ple_vram) {
            const auto t_ple         = std::chrono::steady_clock::now();
            ple_vram_                = DeviceBuffer(static_cast<std::size_t>(ple_total_bytes));
            const std::size_t sbytes = static_cast<std::size_t>(ple_store_->shard_bytes());
            PinnedHostBuffer stage[2] = {PinnedHostBuffer(sbytes), PinnedHostBuffer(sbytes)};
            try {
                auto* dst_base = static_cast<std::uint8_t*>(ple_vram_.p);
                for (int s = 0; s < io::kNgramShards; ++s) {
                    const int slot = s & 1;
                    if (s >= 2) CUDA_CHECK(cudaEventSynchronize(stage_done_[slot]));
                    ple_store_->read_shard(s, stage[slot].data());
                    CUDA_CHECK(cudaMemcpyAsync(dst_base + std::size_t(s) * sbytes,
                                               stage[slot].data(), sbytes, cudaMemcpyHostToDevice,
                                               stream_));
                    CUDA_CHECK(cudaEventRecord(stage_done_[slot], stream_));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } catch (...) {
                cudaStreamSynchronize(stream_);  // Complete any upload before unpinning its source.
                throw;
            }

            const io::PleParams& pp        = ple_store_->params();
            ple_device_table_.data         = static_cast<const std::uint8_t*>(ple_vram_.p);
            ple_device_table_.eos          = pp.eos;
            ple_device_table_.weight_scale = pp.weight_scale;
            std::copy_n(pp.multipliers, 3, ple_device_table_.multipliers);
            std::copy_n(pp.head_sizes, io::kNgramHeads, ple_device_table_.head_sizes);
            std::copy_n(pp.head_offsets, io::kNgramHeads, ple_device_table_.head_offsets);
            ple_store_->release_host_mappings();

            const double ple_secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple).count();
            spdlog::info("loaded PLE table into VRAM ({:.2f} GiB in {:.2f} s)",
                         double(ple_total_bytes) / double(1ULL << 30), ple_secs);
        } else {
            constexpr std::size_t row_bytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;
            // Buffer 0 is also the mapped input for padded batched decode/verify graphs.
            ple_buf_[0] = MappedHostBuffer(std::size_t(ws().options.max_tokens) * row_bytes);
            ple_buf_[1] = MappedHostBuffer(std::size_t(options_.prefill_chunk) * row_bytes);
            ple_store_->start_background_prewarm();
        }
        // Room for tokens[T+1] + positions[T] + hpair[2] + mrope_pos[3*(T+1)] +
        // vision_chunk_pos[T] + block_table_delta[max_pages_per_seq].
        const std::size_t in_bytes =
            sizeof(int32_t) * (6 * std::size_t(options_.prefill_chunk) +
                               std::size_t(state_->max_pages_per_seq()) + 64);
        for (int i = 0; i < 2; ++i) {
            input_staging_[i] = std::make_unique<PinnedHostBuffer>(in_bytes);
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&prefill_near_done_, cudaEventDisableTiming));
        prefill_sample_dev_ = DeviceBuffer(
            std::max(sizeof(PrefillSampleScratch), sizeof(PrefillBatchSampleScratch)));
        prefill_sample_dev_.fill(0);
        prefill_mask_words_ = (static_cast<std::size_t>(dims::kVocab / options_.tp_size) + 31u) / 32u;
        const std::size_t pmask_bytes =
            static_cast<std::size_t>(kMaxPackedPrefillSeqs) * prefill_mask_words_ * sizeof(uint32_t);
        prefill_mask_dev_   = DeviceBuffer(pmask_bytes);
        prefill_mask_stage_ = std::make_unique<PinnedHostBuffer>(pmask_bytes);
        prefill_mask_dev_.fill(0xFF);
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    ForwardContext ctx;
    ctx.weights          = &weights_;
    ctx.state            = state_.get();
    ctx.ws               = &workspace_->get();
    ctx.ple_rows         = ple_in_vram() ? nullptr : ple_staging_device();
    ctx.ple_weight_scale = ple_store_->weight_scale();
    ctx.ple_device_table = ple_device_table_;
    ctx.dense_bf16       = options_.dense_bf16;
    ctx.fp8_path         = options_.fp8_path;
    ctx.cublas           = cublas_.get();
    ctx.bg_stream        = bg_stream_;
    ctx.aux_stream       = aux_stream_;
    ctx.dflash           = has_dflash ? &dflash_weights_ : nullptr;
    ctx.loop             = loop_weights_.loaded() ? &loop_weights_ : nullptr;
    ctx.comm             = comm_.get();
    ctx.tp_size          = options_.tp_size;
    ctx.tp_rank          = options_.tp_rank;
    forward_             = std::make_unique<Forward>(ctx);

    reset_sequence();
    if (comm_ && comm_->is_distributed()) {
        comm_->barrier();
    }
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
        forward_.reset();
        if (bg_stream_) {
            cudaStreamSynchronize(bg_stream_);
            cudaStreamDestroy(bg_stream_);
        }
        if (aux_stream_) {
            cudaStreamSynchronize(aux_stream_);
            cudaStreamDestroy(aux_stream_);
        }
        for (auto& ev : stage_done_) {
            if (ev) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        if (prefill_near_done_) {
            cudaEventDestroy(prefill_near_done_);
            prefill_near_done_ = nullptr;
        }
        cudaStreamDestroy(stream_);
    }
    comm_.reset();
}

void ModelRuntime::sync_stage_slot(int32_t slot) {
    if (slot < 0 || slot >= 2 || stage_done_[slot] == nullptr) return;
    CUDA_CHECK(cudaEventSynchronize(stage_done_[slot]));
}

void ModelRuntime::sync_prefill_near_done() {
    if (!prefill_near_done_pending_ || prefill_near_done_ == nullptr) return;
    CUDA_CHECK(cudaEventSynchronize(prefill_near_done_));
    prefill_near_done_pending_ = false;
}

void ModelRuntime::drain_async_prefill() {
    if (!async_tail_pending_) return;
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    prefill_near_done_pending_ = false;
    async_tail_pending_        = false;
}

void ModelRuntime::reset_sequence() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    prefill_near_done_pending_ = false;
    async_tail_pending_        = false;
    state_->reset(stream_);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_    = io::NgramHistory::start(eos);
    position_   = 0;
    rope_delta_ = 0;
    last_rows_  = 0;
    reset_dflash_supplement();
}

EncodedVisionBatch ModelRuntime::encode_vision(std::span<const VisionImageInput> images,
                                               int32_t min_token_pos) {
    EncodedVisionBatch batch;
    if (images.empty()) return batch;
    if (!vision_encoder_) {
        throw std::runtime_error("encode_vision: vision encoder is not loaded");
    }
    int64_t total_tokens = 0;
    for (const auto& img : images) {
        if (img.token_offset + img.token_count <= min_token_pos) continue;
        total_tokens += img.token_count;
    }
    if (total_tokens <= 0) return batch;

    const std::size_t need_bytes =
        static_cast<std::size_t>(total_tokens) * dims::kHidden * sizeof(__nv_bfloat16);
    if (vision_embed_buf_.bytes < need_bytes) {
        vision_embed_buf_ = DeviceBuffer(need_bytes);
    }
    auto* dst = static_cast<__nv_bfloat16*>(vision_embed_buf_.p);
    batch.token_positions.reserve(static_cast<std::size_t>(total_tokens));
    int64_t cursor = 0;
    for (const auto& img : images) {
        if (img.token_offset + img.token_count <= min_token_pos) continue;
        vision_encoder_->encode_image(img.patches, img.grid_h, img.grid_w,
                                      dst + cursor * dims::kHidden, stream_);
        for (int32_t i = 0; i < img.token_count; ++i) {
            batch.token_positions.push_back(img.token_offset + i);
        }
        cursor += img.token_count;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    batch.embeds = dst;
    return batch;
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    if (++dflash_supp_epoch_ == 0) {
        std::fill(dflash_supp_stamp_.begin(), dflash_supp_stamp_.end(), 0u);
        dflash_supp_epoch_ = 1;
    }
    dflash_supp_count_     = 0;
    dflash_supp_write_pos_ = 0;
    dflash_supp_dirty_     = true;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    const uint32_t ep = dflash_supp_epoch_;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (dflash_supp_stamp_[std::size_t(tok)] == ep) continue;
        if (dflash_supp_count_ < kernels::kDflashMaxSupplement) {
            dflash_supp_ids_[std::size_t(dflash_supp_count_++)] = tok;
        } else {
            const int32_t old_tok = dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)];
            dflash_supp_stamp_[std::size_t(old_tok)]              = 0u;
            dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)] = tok;
            dflash_supp_write_pos_ = (dflash_supp_write_pos_ + 1) % kernels::kDflashMaxSupplement;
        }
        dflash_supp_stamp_[std::size_t(tok)] = ep;
        dflash_supp_dirty_                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s) {
    if (!dflash_supp_dirty_ || dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = dflash_supp_count_;
    if (dflash_supp_count_ > 0) {
        std::memcpy(stage + 4, dflash_supp_ids_.data(),
                    sizeof(int32_t) * std::size_t(dflash_supp_count_));
        CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(dflash_supp_count_),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    dflash_supp_dirty_ = false;
}

uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    return seq_;
}

void ModelRuntime::commit(std::span<const int32_t> tokens) {
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_ = history_.advanced(tokens.data(), int(tokens.size()), eos);
    position_ += int32_t(tokens.size());
    note_dflash_tokens(tokens);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token, const VisionPrefillInput* vision,
                           const ResolvedLoopParameters* loop) {
    if (tokens.empty()) return;
    if (position_ + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens);
    if (!hooks) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        stage_slot_ = 0;
    }
    std::size_t done = 0;
    while (done < tokens.size()) {
        int32_t T =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        if (hooks && hooks->after_chunk) T = std::min(T, 4096 - position_ % 4096);
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks, vision, loop);
        done += std::size_t(T);
    }
    if (vision != nullptr) {
        rope_delta_ = vision->rope_delta;
    }
    if (!hooks) CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, const VisionPrefillInput* vision,
                                 const ResolvedLoopParameters* loop) {
    Workspace& w     = ws();
    const int32_t p0 = position_;

    const bool async_pipe = (hooks == nullptr && vision == nullptr);
    const int32_t slot    = async_pipe ? stage_slot_ : 0;
    if (async_pipe) {
        stage_slot_ ^= 1;
        CUDA_CHECK(cudaEventSynchronize(stage_done_[slot]));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    if (ple_in_vram()) {
        ple_store_->note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else {
        ple_store_->gather_tokens(tokens, T, history_, static_cast<uint8_t*>(ple_buf_[slot].data()));
    }

    auto* stage = static_cast<int32_t*>(input_staging_[slot]->data());
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, stream_));
    if (async_pipe && ple_in_vram()) {
        CUDA_CHECK(cudaEventRecord(stage_done_[slot], stream_));
    }

    StepIo io;
    io.T             = T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = p0 + T - 1;
    io.ple_prev1     = history_.prev1;
    io.ple_prev2     = history_.prev2;
    if (loop != nullptr && loop->depth > 0) {
        const ResolvedLoopParameters nl = loop->normalized();
        io.loop_depth        = nl.depth;
        io.loop_cd_omega     = nl.cd_omega;
        io.loop_cd_ref_first = nl.cd_ref_first ? 1 : 0;
    }
    if (!ple_in_vram()) {
        io.ple_rows = static_cast<const uint8_t*>(ple_buf_[slot].device_ptr());
        if (async_pipe) io.ple_done = stage_done_[slot];
    }

    if (vision != nullptr && vision->mrope_t != nullptr && vision->mrope_h != nullptr &&
        vision->mrope_w != nullptr) {
        const int32_t ld     = T + 1;
        int32_t* mrope_stage = pos + T;
        int32_t* dst_t       = mrope_stage;
        int32_t* dst_h       = mrope_stage + ld;
        int32_t* dst_w       = mrope_stage + 2 * ld;
        std::memcpy(dst_t, vision->mrope_t + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(dst_h, vision->mrope_h + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(dst_w, vision->mrope_w + p0, sizeof(int32_t) * std::size_t(T));
        const int32_t blk_start = (p0 / 4) * 4;
        dst_t[T]                = vision->mrope_t[blk_start];
        dst_h[T]                = vision->mrope_h[blk_start];
        dst_w[T]                = vision->mrope_w[blk_start];
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_pos, mrope_stage, sizeof(int32_t) * std::size_t(3 * ld),
                                   cudaMemcpyHostToDevice, stream_));
        io.mrope_pos = w.mrope_pos;
        io.mrope_ld  = ld;

        if (vision->total_vision_tokens > 0 && vision->vision_embeds != nullptr &&
            vision->vision_token_pos != nullptr) {
            const int32_t* vpos = vision->vision_token_pos;
            const int32_t vn    = vision->total_vision_tokens;
            const int32_t* lo   = std::lower_bound(vpos, vpos + vn, p0);
            const int32_t* hi   = std::lower_bound(lo, vpos + vn, p0 + T);
            const int32_t cnt   = static_cast<int32_t>(hi - lo);
            if (cnt > 0) {
                const int32_t first_idx = static_cast<int32_t>(lo - vpos);
                int32_t* vchunk_stage   = mrope_stage + 3 * ld;
                for (int32_t i = 0; i < cnt; ++i) vchunk_stage[i] = lo[i] - p0;
                CUDA_CHECK(cudaMemcpyAsync(w.vision_chunk_pos, vchunk_stage,
                                           sizeof(int32_t) * std::size_t(cnt),
                                           cudaMemcpyHostToDevice, stream_));
                io.vision_embeds =
                    vision->vision_embeds + std::size_t(first_idx) * dims::kHidden;
                io.vision_chunk_pos = w.vision_chunk_pos;
                io.vision_count     = cnt;
            }
        }
    }

    forward_->embed(io, stream_);
    if (hooks && hooks->after_layer) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        hooks->after_layer(-1, p0, T);
    }
    std::function<void(int32_t)> after_layer;
    if (hooks && hooks->after_layer) {
        after_layer = [&](int32_t l) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->after_layer(l, p0, T);
        };
    }
    const bool early_stop = hooks && hooks->stop_after_layer >= 0;
    if (early_stop) {
        const int32_t stop_l = std::min<int32_t>(hooks->stop_after_layer, dims::kLayers - 1);
        for (int32_t l = 0; l <= stop_l; ++l) {
            forward_->layer(l, io, stream_, /*loop_pass=*/0, /*capture_dflash=*/false);
            if (after_layer) after_layer(l);
        }
    } else {
        forward_->all_layers(io, stream_, after_layer);
        if (hooks && hooks->on_logits) {
            forward_->final_mixer(weights_.mixer(), w.X, T, w.mix, stream_);
            for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
                const int32_t rows = std::min(options_.logit_rows, T - r0);
                forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                hooks->on_logits(p0 + r0, rows, w.logits);
            }
        }
        if (options_.mtp) {
            const int32_t cols = has_next ? T : T - 1;
            if (cols > 0) {
                StepIo mio        = io;
                mio.T             = cols;
                mio.tokens        = w.tokens + 1;
                mio.last_position = p0 + cols - 1;
                forward_->mtp_layer_prefill(w.X, mio, stream_);
            }
        }
        if (dflash_weights_.loaded()) {
            forward_->dflash_context_materialize(T, nullptr, nullptr, p0, stream_);
        }
    }
    if (!async_pipe) CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_   = history_.advanced(tokens, T, eos);
    position_ += T;
    last_rows_ = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_);
}

void ModelRuntime::prefill_paged_chunk(int32_t active_slot, std::span<const int32_t> tokens,
                                       int32_t start_pos, std::span<const int32_t> block_table,
                                       const io::NgramHistory& history,
                                       io::NgramHistory* history_out, bool compute_last_logits,
                                       const kernels::SamplingConfig* sample_cfg, uint64_t seed,
                                       int32_t* first_token_out, const VisionChunkInput* vision,
                                       bool cold_start,
                                       const std::function<void(int32_t)>& on_first_token,
                                       bool sync_after_dflash, int32_t block_table_offset,
                                       bool async_overlap, const uint32_t* local_logit_mask,
                                       const ResolvedLoopParameters* loop) {
    if (tokens.empty()) return;
    const int32_t T = static_cast<int32_t>(tokens.size());
    if (T > options_.prefill_chunk) {
        throw std::invalid_argument("prefill_paged_chunk: chunk exceeds prefill_chunk");
    }
    if (start_pos < 0 || start_pos + T > options_.max_context) {
        throw std::length_error("prefill_paged_chunk: chunk exceeds max_context");
    }

    Workspace& w = ws();

    const bool use_async = async_overlap && !compute_last_logits && (vision == nullptr);
    const int32_t slot   = use_async ? stage_slot_ : 0;
    if (use_async) stage_slot_ ^= 1;
    // Wait until the previous user of `slot` has finished reading input_staging_[slot] / ple_buf_[slot].
    CUDA_CHECK(cudaEventSynchronize(stage_done_[slot]));

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    const io::NgramHistory next_hist = history.advanced(tokens.data(), T, eos);
    if (history_out != nullptr) *history_out = next_hist;

    if (ple_in_vram()) {
        ple_store_->note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else {
        ple_store_->gather_tokens(tokens.data(), T, history,
                                  static_cast<uint8_t*>(ple_buf_[slot].data()));
    }

    auto* stage     = static_cast<int32_t*>(input_staging_[slot]->data());
    int32_t* pos    = stage + T + 1;
    int32_t* hpair  = pos + T;
    int32_t* bt_dst = stage + 6 * T + 8;

    std::memcpy(stage, tokens.data(), sizeof(int32_t) * std::size_t(T));
    stage[T] = 0;
    for (int32_t t = 0; t < T; ++t) pos[t] = start_pos + t;
    hpair[0] = next_hist.prev1;
    hpair[1] = next_hist.prev2;

    if (!block_table.empty()) {
        if (block_table_offset < 0 ||
            block_table_offset + static_cast<int32_t>(block_table.size()) >
                state_->max_pages_per_seq()) {
            throw std::out_of_range("prefill_paged_chunk: block_table range exceeds max_pages_per_seq");
        }
        std::memcpy(bt_dst, block_table.data(), sizeof(int32_t) * block_table.size());
        CUDA_CHECK(cudaMemcpyAsync(state_->block_table_slot(active_slot) + block_table_offset,
                                   bt_dst, sizeof(int32_t) * block_table.size(),
                                   cudaMemcpyHostToDevice, stream_));
    }
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(state_->ple_history_slot(active_slot), hpair, sizeof(int32_t) * 2,
                               cudaMemcpyHostToDevice, stream_));

    const bool do_dflash =
        dflash_weights_.loaded() && (compute_last_logits || T < options_.prefill_chunk);

    StepIo io;
    io.T              = T;
    io.tokens         = w.tokens;
    io.positions      = w.positions;
    io.pass           = Pass::Prefill;
    io.last_position  = start_pos + T - 1;
    io.ple_prev1      = history.prev1;
    io.ple_prev2      = history.prev2;
    io.active_slot    = active_slot;
    io.block_table    = state_->block_table_slot(active_slot);
    io.cold_start     = cold_start;
    io.capture_dflash = do_dflash;
    io.near_done      = use_async ? prefill_near_done_ : nullptr;
    if (loop != nullptr && loop->depth > 0) {
        const ResolvedLoopParameters nl = loop->normalized();
        io.loop_depth        = nl.depth;
        io.loop_cd_omega     = nl.cd_omega;
        io.loop_cd_ref_first = nl.cd_ref_first ? 1 : 0;
    }
    if (!ple_in_vram()) {
        io.ple_rows = static_cast<const uint8_t*>(ple_buf_[slot].device_ptr());
        io.ple_done = stage_done_[slot];
    }

    if (vision != nullptr && vision->mrope_t != nullptr && vision->mrope_h != nullptr &&
        vision->mrope_w != nullptr) {
        const int32_t ld     = T + 1;
        int32_t* mrope_stage = hpair + 2;
        int32_t* dst_t       = mrope_stage;
        int32_t* dst_h       = mrope_stage + ld;
        int32_t* dst_w       = mrope_stage + 2 * ld;
        if (vision->full_prompt_mrope) {
            std::memcpy(dst_t, vision->mrope_t + start_pos, sizeof(int32_t) * std::size_t(T));
            std::memcpy(dst_h, vision->mrope_h + start_pos, sizeof(int32_t) * std::size_t(T));
            std::memcpy(dst_w, vision->mrope_w + start_pos, sizeof(int32_t) * std::size_t(T));
            const int32_t blk_start = (start_pos / 4) * 4;
            dst_t[T]                = vision->mrope_t[blk_start];
            dst_h[T]                = vision->mrope_h[blk_start];
            dst_w[T]                = vision->mrope_w[blk_start];
        } else {
            std::memcpy(dst_t, vision->mrope_t, sizeof(int32_t) * std::size_t(T));
            std::memcpy(dst_h, vision->mrope_h, sizeof(int32_t) * std::size_t(T));
            std::memcpy(dst_w, vision->mrope_w, sizeof(int32_t) * std::size_t(T));
            const int32_t blk_idx = (vision->mrope_len > T) ? T : 0;
            dst_t[T]              = vision->mrope_t[blk_idx];
            dst_h[T]              = vision->mrope_h[blk_idx];
            dst_w[T]              = vision->mrope_w[blk_idx];
        }
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_pos, mrope_stage, sizeof(int32_t) * std::size_t(3 * ld),
                                   cudaMemcpyHostToDevice, stream_));
        io.mrope_pos = w.mrope_pos;
        io.mrope_ld  = ld;

        if (vision->vision_count > 0 && vision->vision_embeds != nullptr &&
            vision->vision_chunk_pos != nullptr) {
            int32_t* vchunk_stage = mrope_stage + 3 * ld;
            std::memcpy(vchunk_stage, vision->vision_chunk_pos,
                        sizeof(int32_t) * std::size_t(vision->vision_count));
            CUDA_CHECK(cudaMemcpyAsync(w.vision_chunk_pos, vchunk_stage,
                                       sizeof(int32_t) * std::size_t(vision->vision_count),
                                       cudaMemcpyHostToDevice, stream_));
            io.vision_embeds    = vision->vision_embeds;
            io.vision_chunk_pos = w.vision_chunk_pos;
            io.vision_count     = vision->vision_count;
        }
    }
    if (ple_in_vram()) {
        CUDA_CHECK(cudaEventRecord(stage_done_[slot], stream_));
    }

    forward_->embed(io, stream_);
    forward_->all_layers(io, stream_);

    if (compute_last_logits && first_token_out != nullptr) {
        const float* x_last = w.X + std::size_t(T - 1) * dims::kStreamHidden;
        forward_->final_mixer(weights_.mixer(), x_last, 1, w.mix, stream_);
        forward_->lm_head(w.mix, 1, w.logits, stream_);

        PrefillSampleScratch h_sc{};
        if (sample_cfg != nullptr) h_sc.cfg = *sample_cfg;
        if (seed != 0) h_sc.cfg.seed = seed;
        h_sc.step_counter = static_cast<uint64_t>(start_pos + T - 1);
        h_sc.token_out    = 0;

        auto* d_sc = static_cast<PrefillSampleScratch*>(prefill_sample_dev_.p);
        CUDA_CHECK(cudaMemcpyAsync(d_sc, &h_sc, sizeof(h_sc), cudaMemcpyHostToDevice, stream_));
        const uint32_t* d_mask = nullptr;
        if (local_logit_mask != nullptr) {
            const std::size_t mbytes = prefill_mask_words_ * sizeof(uint32_t);
            std::memcpy(prefill_mask_stage_->data(), local_logit_mask, mbytes);
            CUDA_CHECK(cudaMemcpyAsync(prefill_mask_dev_.p, prefill_mask_stage_->data(), mbytes,
                                       cudaMemcpyHostToDevice, stream_));
            d_mask = static_cast<const uint32_t*>(prefill_mask_dev_.p);
        }
        if (options_.tp_size > 1) {
            const int32_t v_local = dims::kVocab / options_.tp_size;
            const int32_t v_off   = options_.tp_rank * v_local;
            constexpr int32_t kK  = 20;
            kernels::head_local_topk(w.logits, 1, v_local, v_off, kK, &d_sc->cfg, nullptr,
                                     w.local_topk, stream_, nullptr,
                                     static_cast<unsigned long long*>(w.sample_ws), d_mask, nullptr,
                                     static_cast<int32_t>(prefill_mask_words_));
            comm::launch_tp2_exchange_topk(stream_, comm_->device_handle(), 80u,
                                           reinterpret_cast<const comm::TopKPair*>(w.local_topk),
                                           reinterpret_cast<comm::TopKPair*>(w.peer_topk), 1, kK);
            kernels::head_sample_from_merged_topk(w.local_topk, w.peer_topk, 1, kK, &d_sc->cfg,
                                                  h_sc.cfg.seed, &d_sc->step_counter,
                                                  &d_sc->token_out, nullptr, stream_);
        } else {
            kernels::sample(w.logits, 1, dims::kVocab, &d_sc->cfg, w.positions + (T - 1),
                            kernels::kSamplePurposePrefill, &d_sc->token_out, w.sample_ws,
                            w.sample_ws_bytes, stream_, false, d_mask);
        }
        CUDA_CHECK(cudaMemcpyAsync(first_token_out, &d_sc->token_out, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        prefill_near_done_pending_ = false;
        async_tail_pending_        = false;
        if (on_first_token) {
            on_first_token(*first_token_out);
        }
        if (do_dflash) {
            forward_->dflash_context_materialize(T, nullptr, nullptr, start_pos, stream_,
                                                 active_slot);
            if (sync_after_dflash) {
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } else {
                async_tail_pending_ = true;
            }
        }
    } else {
        if (do_dflash) {
            forward_->dflash_context_materialize(T, nullptr, nullptr, start_pos, stream_,
                                                 active_slot);
        }
        if (use_async) {
            prefill_near_done_pending_ = true;
            async_tail_pending_        = true;
        } else {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            prefill_near_done_pending_ = false;
            async_tail_pending_        = false;
        }
    }
}

void ModelRuntime::prefill_packed_batch(
    std::span<const PackedPrefillRequest> reqs, std::span<int32_t> first_tokens_out,
    const std::function<void(std::span<const int32_t>)>& on_first_tokens,
    bool sync_after_dflash) {
    if (reqs.empty()) return;
    const int32_t K = static_cast<int32_t>(reqs.size());
    if (K > kMaxPackedPrefillSeqs) {
        throw std::invalid_argument("prefill_packed_batch: batch exceeds 32 sequences");
    }
    if (first_tokens_out.size() < reqs.size()) {
        throw std::invalid_argument("prefill_packed_batch: first_tokens_out too small");
    }

    Workspace& w = ws();
    if (K > w.options.logit_rows) {
        throw std::invalid_argument("prefill_packed_batch: K exceeds workspace logit_rows");
    }

    int32_t M_total = 0;
    for (int32_t i = 0; i < K; ++i) {
        const auto& r = reqs[std::size_t(i)];
        if (r.tokens.empty()) {
            throw std::invalid_argument("prefill_packed_batch: empty token span");
        }
        const int32_t Tk = static_cast<int32_t>(r.tokens.size());
        if (r.start_pos < 0 || r.start_pos + Tk > options_.max_context) {
            throw std::length_error("prefill_packed_batch: sequence exceeds max_context");
        }
        M_total += Tk;
    }
    if (M_total > options_.prefill_chunk) {
        throw std::invalid_argument("prefill_packed_batch: M_total exceeds prefill_chunk");
    }

    const int32_t slot = stage_slot_;
    stage_slot_ ^= 1;
    sync_stage_slot(slot);
    auto* stage            = static_cast<int32_t*>(input_staging_[slot]->data());
    int32_t* tok_stage     = stage;
    int32_t* pos_stage     = tok_stage + M_total;
    uint8_t* ple_stage     = ple_in_vram() ? nullptr : static_cast<uint8_t*>(ple_buf_[slot].data());
    const std::size_t ple_row_bytes = std::size_t(dims::kPleHeads) * dims::kPleRowBytes;

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();

    std::array<PackedPrefillSeq, kMaxPackedPrefillSeqs> seqs{};
    PackedPleHistoryTable ple_hist_tbl{};
    ple_hist_tbl.num_items = K;
    PackedRowGatherTable gather_tbl{};
    gather_tbl.num_rows = K;

    bool any_dflash = false;
    int32_t offset  = 0;
    for (int32_t i = 0; i < K; ++i) {
        const auto& r    = reqs[std::size_t(i)];
        const int32_t Tk = static_cast<int32_t>(r.tokens.size());
        std::memcpy(tok_stage + offset, r.tokens.data(), sizeof(int32_t) * std::size_t(Tk));
        for (int32_t t = 0; t < Tk; ++t) {
            pos_stage[offset + t] = r.start_pos + t;
        }
        if (!ple_in_vram()) {
            ple_store_->gather_tokens(r.tokens.data(), Tk, r.history,
                                      ple_stage + std::size_t(offset) * ple_row_bytes);
        }
        const io::NgramHistory next_hist = r.history.advanced(r.tokens.data(), Tk, eos);
        if (r.history_out) *r.history_out = next_hist;
        ple_hist_tbl.items[i]     = PackedPleHistoryItem{r.active_slot, next_hist.prev1, next_hist.prev2};
        gather_tbl.row_indices[i] = offset + Tk - 1;

        PackedPrefillSeq& s = seqs[std::size_t(i)];
        s.active_slot       = r.active_slot;
        s.offset            = offset;
        s.length            = Tk;
        s.start_pos         = r.start_pos;
        s.ple_prev1         = r.history.prev1;
        s.ple_prev2         = r.history.prev2;
        s.block_table       = state_->block_table_slot(r.active_slot);
        s.cold_start        = r.cold_start;
        if (r.enable_dflash) any_dflash = true;
        offset += Tk;
    }

    if (ple_in_vram()) {
        ple_store_->note_lookups(static_cast<std::uint64_t>(M_total) * io::kNgramHeads);
    }

    CUDA_CHECK(cudaMemcpyAsync(w.tokens, tok_stage, sizeof(int32_t) * std::size_t(M_total),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos_stage, sizeof(int32_t) * std::size_t(M_total),
                               cudaMemcpyHostToDevice, stream_));

    const bool do_dflash =
        dflash_weights_.loaded() && any_dflash && (M_total <= w.dflash_max_ctx_rows);

    const auto resolve_req_loop = [&](const PackedPrefillRequest& r) -> ResolvedLoopParameters {
        return (r.loop.depth > 0) ? r.loop.normalized() : default_loop_params();
    };
    const ResolvedLoopParameters batch_loop = resolve_req_loop(reqs[0]);
    const std::uint64_t batch_loop_key      = batch_loop.cache_key();
    for (int32_t i = 1; i < K; ++i) {
        if (resolve_req_loop(reqs[std::size_t(i)]).cache_key() != batch_loop_key) {
            throw std::invalid_argument("prefill_packed_batch: mixed loop configurations in batch");
        }
    }

    PackedPrefillIo pio;
    pio.M_total           = M_total;
    pio.tokens            = w.tokens;
    pio.positions         = w.positions;
    if (!ple_in_vram()) {
        pio.ple_rows = static_cast<const uint8_t*>(ple_buf_[slot].device_ptr());
        pio.ple_done = stage_done_[slot];
    } else {
        CUDA_CHECK(cudaEventRecord(stage_done_[slot], stream_));
    }
    pio.seqs              = seqs.data();
    pio.num_seqs          = K;
    pio.capture_dflash    = do_dflash;
    pio.loop_depth        = batch_loop.depth;
    pio.loop_cd_omega     = batch_loop.cd_omega;
    pio.loop_cd_ref_first = batch_loop.cd_ref_first ? 1 : 0;

    forward_->packed_prefill(pio, stream_);

    step_scatter_ple_history(state_->ple_history_dev(), ple_hist_tbl, stream_);
    step_gather_rows_f32(w.X, gather_tbl, dims::kStreamHidden, w.X_mtp, stream_);

    forward_->final_mixer(weights_.mixer(), w.X_mtp, K, w.mix, stream_);
    forward_->lm_head(w.mix, K, w.logits, stream_);

    PrefillBatchSampleScratch h_bs{};
    int32_t num_masked = 0;
    auto* pmask_stage  = static_cast<uint32_t*>(prefill_mask_stage_->data());
    for (int32_t i = 0; i < K; ++i) {
        const auto& r             = reqs[std::size_t(i)];
        const auto& s             = seqs[std::size_t(i)];
        h_bs.cfgs[i]              = r.sampling;
        if (r.seed != 0) h_bs.cfgs[i].seed = r.seed;
        h_bs.seeds[i]          = h_bs.cfgs[i].seed;
        h_bs.step_counters[i]  = static_cast<uint64_t>(s.start_pos + s.length - 1);
        h_bs.last_positions[i] = s.start_pos + s.length - 1;
        h_bs.tokens_out[i]     = 0;
        if (r.local_logit_mask != nullptr) {
            std::memcpy(pmask_stage + std::size_t(num_masked) * prefill_mask_words_,
                        r.local_logit_mask, prefill_mask_words_ * sizeof(uint32_t));
            h_bs.mask_row_idx[i] = num_masked++;
        } else {
            h_bs.mask_row_idx[i] = -1;
        }
    }

    auto* d_bs = static_cast<PrefillBatchSampleScratch*>(prefill_sample_dev_.p);
    CUDA_CHECK(cudaMemcpyAsync(d_bs, &h_bs, sizeof(h_bs), cudaMemcpyHostToDevice, stream_));
    const uint32_t* d_pmasks = nullptr;
    if (num_masked > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            prefill_mask_dev_.p, prefill_mask_stage_->data(),
            static_cast<std::size_t>(num_masked) * prefill_mask_words_ * sizeof(uint32_t),
            cudaMemcpyHostToDevice, stream_));
        d_pmasks = static_cast<const uint32_t*>(prefill_mask_dev_.p);
    }

    if (options_.tp_size > 1) {
        const int32_t v_local = dims::kVocab / options_.tp_size;
        const int32_t v_off   = options_.tp_rank * v_local;
        constexpr int32_t kK  = 20;
        kernels::head_local_topk_batched(w.logits, K, v_local, v_off, kK, d_bs->cfgs, nullptr,
                                         w.local_topk, stream_, nullptr, 1,
                                         static_cast<unsigned long long*>(w.sample_ws), d_pmasks,
                                         d_pmasks ? d_bs->mask_row_idx : nullptr,
                                         static_cast<int32_t>(prefill_mask_words_));
        comm::launch_tp2_exchange_topk(stream_, comm_->device_handle(), 80u,
                                       reinterpret_cast<const comm::TopKPair*>(w.local_topk),
                                       reinterpret_cast<comm::TopKPair*>(w.peer_topk), K, kK);
        kernels::head_sample_from_merged_topk_batched(
            w.local_topk, w.peer_topk, K, kK, d_bs->cfgs, d_bs->seeds, d_bs->step_counters,
            d_bs->tokens_out, nullptr, stream_);
    } else {
        for (int32_t i = 0; i < K; ++i) {
            const uint32_t* row_mask =
                (h_bs.mask_row_idx[i] >= 0)
                    ? (d_pmasks + static_cast<std::size_t>(h_bs.mask_row_idx[i]) * prefill_mask_words_)
                    : nullptr;
            kernels::sample(w.logits + std::size_t(i) * dims::kVocab, 1, dims::kVocab,
                            &d_bs->cfgs[i], &d_bs->last_positions[i],
                            kernels::kSamplePurposePrefill, &d_bs->tokens_out[i], w.sample_ws,
                            w.sample_ws_bytes, stream_, false, row_mask);
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(first_tokens_out.data(), d_bs->tokens_out,
                               sizeof(int32_t) * std::size_t(K), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    prefill_near_done_pending_ = false;
    async_tail_pending_        = false;
    if (on_first_tokens) {
        on_first_tokens(first_tokens_out.subspan(0, std::size_t(K)));
    }
    if (do_dflash) {
        forward_->packed_dflash_context_materialize(pio, stream_);
        if (sync_after_dflash) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            async_tail_pending_ = true;
        }
    }
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : state_->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}

void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history) {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, stream_));
        src += (r.bytes + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_  = position;
    history_   = history;
    last_rows_ = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "tp=" << options_.tp_size << " rank=" << options_.tp_rank << ", "
      << "dense " << double(weights_.dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_.experts_vram_bytes()) / kGiB << " GiB, "
      << "state " << double(state_->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE " << (ple_in_vram() ? "vram " : "mmap ")
      << double(ple_store_->table_bytes()) / kGiB << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk
      << ", slots " << options_.max_running << ", kv_pages " << state_->kv_pages() << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    }
    if (vision_encoder_) {
        o << ", vision " << double(vision_encoder_->vram_bytes()) / double(1 << 20) << " MiB";
    }
    if (loop_weights_.loaded()) {
        o << ", loop T=" << loop_weights_.num_passes() << " ("
          << double(loop_weights_.vram_bytes()) / double(1 << 20) << " MiB)";
    }
    return o.str();
}

}  // namespace qwengine::model
