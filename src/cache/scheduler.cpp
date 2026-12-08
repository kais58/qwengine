#include "cache/scheduler.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qwengine::cache {

namespace {

constexpr std::uint32_t kStepPlanMagic = 0x51575350u;  // "QWSP"
constexpr std::uint32_t kStepPlanVersion = 3u;
constexpr std::uint32_t kPackedShortPrefillMaxTokens = 512u;
constexpr std::size_t kPackedShortPrefillMaxReqs = 32u;

enum class BatchSpecMode : std::uint8_t {
    V2Agg = 0,
    Spec4Hi = 1,
    Nospec24 = 2,
    Spec2_16 = 3,
    V2T8Mid = 4,
    V2T8All = 5,
};

struct SpecScheduleEntry {
    int max_b = 0;
    int width = 1;
};

const std::vector<SpecScheduleEntry>& custom_spec_schedule() noexcept {
    static const std::vector<SpecScheduleEntry> sched = [] {
        std::vector<SpecScheduleEntry> out;
        const char* env = std::getenv("QWENGINE_SPEC_SCHEDULE");
        if (env == nullptr || env[0] == '\0') return out;
        std::string_view sv(env);
        while (!sv.empty()) {
            const std::size_t comma = sv.find(',');
            const std::string_view tok =
                (comma == std::string_view::npos) ? sv : sv.substr(0, comma);
            const std::size_t colon = tok.find(':');
            if (colon != std::string_view::npos && colon > 0 && colon + 1 < tok.size()) {
                const int b = std::atoi(std::string(tok.substr(0, colon)).c_str());
                const int w = std::atoi(std::string(tok.substr(colon + 1)).c_str());
                if (b > 0 && w >= 1) {
                    out.push_back(SpecScheduleEntry{b, w});
                }
            }
            if (comma == std::string_view::npos) break;
            sv.remove_prefix(comma + 1);
        }
        return out;
    }();
    return sched;
}

BatchSpecMode batch_spec_mode() noexcept {
    static const BatchSpecMode mode = [] {
        const char* env = std::getenv("QWENGINE_BATCH_SPEC_MODE");
        if (env == nullptr || env[0] == '\0') return BatchSpecMode::V2Agg;
        const std::string_view sv(env);
        if (sv == "v2_agg" || sv == "auto") return BatchSpecMode::V2Agg;
        if (sv == "v2_t8mid") return BatchSpecMode::V2T8Mid;
        if (sv == "v2_t8all") return BatchSpecMode::V2T8All;
        if (sv == "spec4_hi") return BatchSpecMode::Spec4Hi;
        if (sv == "nospec_24") return BatchSpecMode::Nospec24;
        if (sv == "spec2_16") return BatchSpecMode::Spec2_16;
        return BatchSpecMode::V2Agg;
    }();
    return mode;
}

int select_batch_spec_width(int active_dec, int default_spec_width) noexcept {
    if (default_spec_width <= 1) return 1;
    const auto& custom = custom_spec_schedule();
    if (!custom.empty()) {
        int width = custom.back().width;
        for (const auto& e : custom) {
            if (active_dec <= e.max_b) {
                width = e.width;
                break;
            }
        }
        return std::clamp(width, 1, default_spec_width);
    }
    int width = default_spec_width;
    switch (batch_spec_mode()) {
    case BatchSpecMode::V2Agg:
        // B=1 allows up to T=8 (7 drafts); B>=2 caps at T=4 (3 drafts, kBlk=4 -> single SWA
        // q_half and tight MoE active-expert footprint) with causal BATCH_SPEC_CONF trimming below.
        width = (active_dec <= 1) ? 8 : 4;
        break;
    case BatchSpecMode::V2T8Mid:
        width = (active_dec <= 4) ? 8 : 4;
        break;
    case BatchSpecMode::V2T8All:
        width = 8;
        break;
    case BatchSpecMode::Spec4Hi:
        if (active_dec >= 9) width = 4;
        else if (active_dec >= 5) width = 1;
        else if (active_dec >= 3) width = 2;
        else if (active_dec >= 2) width = 4;
        else width = 8;
        break;
    case BatchSpecMode::Nospec24:
        if (active_dec >= 5) width = 1;
        else if (active_dec >= 3) width = 2;
        else if (active_dec >= 2) width = 4;
        else width = 8;
        break;
    case BatchSpecMode::Spec2_16:
        if (active_dec >= 25) width = 4;
        else if (active_dec >= 13) width = 1;
        else if (active_dec >= 5) width = 2;
        else if (active_dec >= 2) width = 4;
        else width = 8;
        break;
    }
    return std::clamp(width, 1, default_spec_width);
}

bool float_bits_equal(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

bool sampling_equal(const ResolvedSamplingParameters& a,
                    const ResolvedSamplingParameters& b) noexcept {
    return float_bits_equal(a.temperature, b.temperature) && a.top_k == b.top_k &&
           float_bits_equal(a.top_p, b.top_p) && float_bits_equal(a.min_p, b.min_p) &&
           float_bits_equal(a.presence_penalty, b.presence_penalty) &&
           float_bits_equal(a.frequency_penalty, b.frequency_penalty) && a.seed == b.seed &&
           float_bits_equal(a.repetition_penalty, b.repetition_penalty) && a.replay_seed == b.replay_seed;
}

class BinaryWriter {
public:
    void write_u8(std::uint8_t v) { buf_.push_back(v); }
    void write_bool(bool v) { write_u8(v ? 1u : 0u); }

    void write_u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            buf_.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
        }
    }

    void write_i32(std::int32_t v) { write_u32(std::bit_cast<std::uint32_t>(v)); }

    void write_u64(std::uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            buf_.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
        }
    }

    void write_f32(float v) { write_u32(std::bit_cast<std::uint32_t>(v)); }

    void write_i32_vec(const std::vector<std::int32_t>& vec) {
        write_u32(static_cast<std::uint32_t>(vec.size()));
        for (std::int32_t x : vec) {
            write_i32(x);
        }
    }

    void write_filter(const TokenFilter& f) {
        write_i32_vec(f.ids);
        write_bool(f.exclude);
    }

    void write_sampling(const ResolvedSamplingParameters& s) {
        write_f32(s.temperature);
        write_i32(s.top_k);
        write_f32(s.top_p);
        write_f32(s.min_p);
        write_f32(s.presence_penalty);
        write_f32(s.frequency_penalty);
        write_u64(s.seed);
        write_f32(s.repetition_penalty);
        write_bool(s.replay_seed);
    }

    void write_loop(const ResolvedLoopParameters& lp) {
        const ResolvedLoopParameters n = lp.normalized();
        write_i32(n.depth);
        write_f32(n.cd_omega);
        write_bool(n.cd_ref_first);
    }

    void write_ckpt_ops(std::span<const StepPlan::CheckpointOp> ops) {
        write_u32(static_cast<std::uint32_t>(ops.size()));
        for (const auto& op : ops) {
            write_u8(static_cast<std::uint8_t>(op.type));
            write_i32(op.active_slot);
            write_i32(op.ckpt_slot);
            write_i32(op.dflash_tip_slot);
            write_i32(op.loop_passes);
        }
    }

    void write_prefill_chunk(const StepPlan::PrefillChunkPlan& pf) {
        write_i32(pf.active_slot);
        write_u64(pf.request_id);
        write_u32(pf.start_pos);
        write_i32_vec(pf.tokens);
        write_i32_vec(pf.repetition_prompt);
        write_i32_vec(pf.penalty_history);
        write_i32_vec(pf.kv_pages_for_chunk);
        write_u32(pf.block_table_offset);
        write_i32_vec(pf.block_table_delta);
        write_bool(pf.is_final_chunk);
        write_bool(pf.reset_active_slot);
        write_i32(pf.history_prev1);
        write_i32(pf.history_prev2);
        write_i32(pf.rope_delta);
        write_bool(pf.enable_dflash);
        write_sampling(pf.sampling);
        write_loop(pf.loop);
        write_i32(pf.forced_token);
        write_filter(pf.token_filter);
        write_bool(pf.has_logit_mask);
    }

    [[nodiscard]] std::vector<std::uint8_t> take() { return std::move(buf_); }

private:
    std::vector<std::uint8_t> buf_;
};

class BinaryReader {
public:
    explicit BinaryReader(std::span<const std::uint8_t> data) : data_(data) {}

    std::uint8_t read_u8() {
        require_bytes(1);
        return data_[pos_++];
    }

    bool read_bool() {
        const std::uint8_t v = read_u8();
        if (v > 1u) {
            throw std::runtime_error("StepPlan::deserialize: invalid bool value");
        }
        return v != 0u;
    }

    std::uint32_t read_u32() {
        require_bytes(4);
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= static_cast<std::uint32_t>(data_[pos_++]) << (i * 8);
        }
        return v;
    }

    std::int32_t read_i32() { return std::bit_cast<std::int32_t>(read_u32()); }

    std::uint64_t read_u64() {
        require_bytes(8);
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(data_[pos_++]) << (i * 8);
        }
        return v;
    }

    float read_f32() { return std::bit_cast<float>(read_u32()); }

    std::vector<std::int32_t> read_i32_vec() {
        const std::uint32_t n = read_u32();
        require_bytes(static_cast<std::size_t>(n) * 4u);
        std::vector<std::int32_t> vec;
        vec.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            vec.push_back(read_i32());
        }
        return vec;
    }

    TokenFilter read_filter() {
        return {read_i32_vec(), read_bool()};
    }

    ResolvedSamplingParameters read_sampling() {
        ResolvedSamplingParameters s;
        s.temperature = read_f32();
        s.top_k = read_i32();
        s.top_p = read_f32();
        s.min_p = read_f32();
        s.presence_penalty = read_f32();
        s.frequency_penalty = read_f32();
        s.seed = read_u64();
        s.repetition_penalty = read_f32();
        s.replay_seed = read_bool();
        return s;
    }

    ResolvedLoopParameters read_loop() {
        ResolvedLoopParameters lp;
        lp.depth = read_i32();
        lp.cd_omega = read_f32();
        lp.cd_ref_first = read_bool();
        return lp.normalized();
    }

    std::vector<StepPlan::CheckpointOp> read_ckpt_ops() {
        const std::uint32_t n = read_u32();
        require_bytes(static_cast<std::size_t>(n) * 17u);
        std::vector<StepPlan::CheckpointOp> ops;
        ops.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            StepPlan::CheckpointOp op;
            const std::uint8_t t = read_u8();
            if (t > 1u) {
                throw std::runtime_error("StepPlan::deserialize: invalid CheckpointOp::Type");
            }
            op.type = static_cast<StepPlan::CheckpointOp::Type>(t);
            op.active_slot = read_i32();
            op.ckpt_slot = read_i32();
            op.dflash_tip_slot = read_i32();
            op.loop_passes = read_i32();
            ops.push_back(op);
        }
        return ops;
    }

    StepPlan::PrefillChunkPlan read_prefill_chunk() {
        StepPlan::PrefillChunkPlan pf;
        pf.active_slot = read_i32();
        pf.request_id = read_u64();
        pf.start_pos = read_u32();
        pf.tokens = read_i32_vec();
        pf.repetition_prompt = read_i32_vec();
        pf.penalty_history = read_i32_vec();
        pf.kv_pages_for_chunk = read_i32_vec();
        pf.block_table_offset = read_u32();
        pf.block_table_delta = read_i32_vec();
        pf.is_final_chunk = read_bool();
        pf.reset_active_slot = read_bool();
        pf.history_prev1 = read_i32();
        pf.history_prev2 = read_i32();
        pf.rope_delta = read_i32();
        pf.enable_dflash = read_bool();
        pf.sampling = read_sampling();
        pf.loop = read_loop();
        pf.forced_token = read_i32();
        pf.token_filter = read_filter();
        pf.has_logit_mask = read_bool();
        return pf;
    }

    void require_eof() const {
        if (pos_ != data_.size()) {
            throw std::runtime_error("StepPlan::deserialize: trailing bytes in buffer");
        }
    }

private:
    void require_bytes(std::size_t n) const {
        if (n > data_.size() - pos_) {
            throw std::runtime_error("StepPlan::deserialize: truncated buffer");
        }
    }

    std::span<const std::uint8_t> data_;
    std::size_t pos_ = 0;
};

}  // namespace

// ---- StepPlan equality & binary serialization ----

bool StepPlan::PrefillChunkPlan::operator==(const PrefillChunkPlan& other) const noexcept {
    return active_slot == other.active_slot && request_id == other.request_id &&
           start_pos == other.start_pos && tokens == other.tokens &&
           repetition_prompt == other.repetition_prompt &&
           penalty_history == other.penalty_history &&
           kv_pages_for_chunk == other.kv_pages_for_chunk &&
           block_table_offset == other.block_table_offset &&
           block_table_delta == other.block_table_delta &&
           is_final_chunk == other.is_final_chunk &&
           reset_active_slot == other.reset_active_slot &&
           history_prev1 == other.history_prev1 && history_prev2 == other.history_prev2 &&
           rope_delta == other.rope_delta && enable_dflash == other.enable_dflash &&
           token_filter == other.token_filter && forced_token == other.forced_token &&
           has_logit_mask == other.has_logit_mask && sampling_equal(sampling, other.sampling) &&
           loop == other.loop;
}

bool StepPlan::DecodeEntry::operator==(const DecodeEntry& other) const noexcept {
    return active_slot == other.active_slot && request_id == other.request_id &&
           pos == other.pos && last_token == other.last_token &&
           spec_width == other.spec_width && block_table_offset == other.block_table_offset &&
           kv_pages_delta == other.kv_pages_delta && sampling_equal(sampling, other.sampling) &&
           loop == other.loop && enable_dflash == other.enable_dflash &&
           seq_step == other.seq_step && rope_delta == other.rope_delta &&
           token_filter == other.token_filter && forced_token == other.forced_token &&
           has_logit_mask == other.has_logit_mask && forced_count == other.forced_count &&
           max_valid_drafts == other.max_valid_drafts &&
           has_override_drafts == other.has_override_drafts &&
           override_keep_dflash_dists == other.override_keep_dflash_dists &&
           override_drafts == other.override_drafts &&
           lookup_drafts == other.lookup_drafts &&
           float_bits_equal(lookup_log_prob, other.lookup_log_prob) &&
           lookup_confident == other.lookup_confident;
}

bool StepPlan::operator==(const StepPlan& other) const noexcept {
    return kind == other.kind && step_id == other.step_id && pre_ops == other.pre_ops &&
           post_ops == other.post_ops && prefill == other.prefill &&
           prefill_batch == other.prefill_batch && decode_entries == other.decode_entries;
}

std::vector<std::uint8_t> StepPlan::serialize() const {
    BinaryWriter w;
    w.write_u32(kStepPlanMagic);
    w.write_u32(kStepPlanVersion);
    w.write_u8(static_cast<std::uint8_t>(kind));
    w.write_u64(step_id);
    w.write_ckpt_ops(pre_ops);
    w.write_ckpt_ops(post_ops);

    if (kind == Kind::PrefillChunk) {
        w.write_prefill_chunk(prefill);
    } else if (kind == Kind::PrefillBatch) {
        w.write_u32(static_cast<std::uint32_t>(prefill_batch.size()));
        for (const auto& pf : prefill_batch) {
            w.write_prefill_chunk(pf);
        }
    } else if (kind == Kind::DecodeBatch) {
        w.write_u32(static_cast<std::uint32_t>(decode_entries.size()));
        for (const auto& e : decode_entries) {
            w.write_i32(e.active_slot);
            w.write_u64(e.request_id);
            w.write_u32(e.pos);
            w.write_i32(e.last_token);
            w.write_i32(e.spec_width);
            w.write_u32(e.block_table_offset);
            w.write_i32_vec(e.kv_pages_delta);
            w.write_sampling(e.sampling);
            w.write_loop(e.loop);
            w.write_bool(e.enable_dflash);
            w.write_u32(e.seq_step);
            w.write_i32(e.rope_delta);
            w.write_i32(e.forced_token);
            w.write_filter(e.token_filter);
            w.write_bool(e.has_logit_mask);
            w.write_i32(e.forced_count);
            w.write_i32(e.max_valid_drafts);
            w.write_bool(e.has_override_drafts);
            w.write_bool(e.override_keep_dflash_dists);
            w.write_i32_vec(e.override_drafts);
            w.write_i32_vec(e.lookup_drafts);
            w.write_f32(e.lookup_log_prob);
            w.write_bool(e.lookup_confident);
        }
    }

    return w.take();
}

StepPlan StepPlan::deserialize(std::span<const std::uint8_t> bytes) {
    BinaryReader r(bytes);
    const std::uint32_t magic = r.read_u32();
    if (magic != kStepPlanMagic) {
        throw std::runtime_error("StepPlan::deserialize: bad magic");
    }
    const std::uint32_t version = r.read_u32();
    if (version != kStepPlanVersion) {
        throw std::runtime_error("StepPlan::deserialize: unsupported version");
    }

    StepPlan plan;
    const std::uint8_t kind_raw = r.read_u8();
    if (kind_raw > static_cast<std::uint8_t>(Kind::PrefillBatch)) {
        throw std::runtime_error("StepPlan::deserialize: invalid StepPlan::Kind");
    }
    plan.kind = static_cast<Kind>(kind_raw);
    plan.step_id = r.read_u64();
    plan.pre_ops = r.read_ckpt_ops();
    plan.post_ops = r.read_ckpt_ops();

    if (plan.kind == Kind::PrefillChunk) {
        plan.prefill = r.read_prefill_chunk();
    } else if (plan.kind == Kind::PrefillBatch) {
        const std::uint32_t n = r.read_u32();
        if (n > kPackedShortPrefillMaxReqs) throw std::runtime_error("oversized prefill batch");
        plan.prefill_batch.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            plan.prefill_batch.push_back(r.read_prefill_chunk());
        }
    } else if (plan.kind == Kind::DecodeBatch) {
        const std::uint32_t n = r.read_u32();
        if (n > 32u) throw std::runtime_error("oversized decode batch");
        plan.decode_entries.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            DecodeEntry e;
            e.active_slot = r.read_i32();
            e.request_id = r.read_u64();
            e.pos = r.read_u32();
            e.last_token = r.read_i32();
            e.spec_width = r.read_i32();
            e.block_table_offset = r.read_u32();
            e.kv_pages_delta = r.read_i32_vec();
            e.sampling = r.read_sampling();
            e.loop = r.read_loop();
            e.enable_dflash = r.read_bool();
            e.seq_step = r.read_u32();
            e.rope_delta = r.read_i32();
            e.forced_token = r.read_i32();
            e.token_filter = r.read_filter();
            e.has_logit_mask = r.read_bool();
            e.forced_count = r.read_i32();
            e.max_valid_drafts = r.read_i32();
            e.has_override_drafts = r.read_bool();
            e.override_keep_dflash_dists = r.read_bool();
            e.override_drafts = r.read_i32_vec();
            e.lookup_drafts = r.read_i32_vec();
            e.lookup_log_prob = r.read_f32();
            e.lookup_confident = r.read_bool();
            plan.decode_entries.push_back(std::move(e));
        }
    }

    r.require_eof();
    return plan;
}

std::vector<std::uint8_t> StepPlan::serialize_ops(std::span<const CheckpointOp> ops) {
    BinaryWriter w;
    w.write_ckpt_ops(ops);
    return w.take();
}

std::vector<StepPlan::CheckpointOp> StepPlan::deserialize_ops(std::span<const std::uint8_t> bytes) {
    BinaryReader r(bytes);
    auto ops = r.read_ckpt_ops();
    r.require_eof();
    return ops;
}

// ---- Scheduler ----

Scheduler::Scheduler(SchedulerConfig config, KvBlockAllocator& kv_alloc,
                     ActiveSlotPool& active_pool, GdnCheckpointPool& gdn_pool,
                     DFlashTipCache& dflash_tips, RadixTree& radix_tree)
    : config_(config),
      kv_alloc_(kv_alloc),
      active_pool_(active_pool),
      gdn_pool_(gdn_pool),
      dflash_tips_(dflash_tips),
      radix_(radix_tree) {
    if (config_.max_running <= 0) {
        throw std::invalid_argument("Scheduler: max_running must be positive");
    }
    if (config_.max_pending <= 0) {
        throw std::invalid_argument("Scheduler: max_pending must be positive");
    }
    if (config_.prefill_chunk_size <= 0 || (config_.prefill_chunk_size % dims::kMaxStepTokens) != 0) {
        throw std::invalid_argument(
            "Scheduler: prefill_chunk_size must be a positive multiple of the model step width");
    }
    if (config_.mixed_prefill_chunk_size < 0 ||
        (config_.mixed_prefill_chunk_size % kPageSize) != 0) {
        throw std::invalid_argument(
            "Scheduler: mixed_prefill_chunk_size must be 0 or a positive multiple of kPageSize (64)");
    }
    if (config_.high_load_mixed_prefill_chunk_size < 0 ||
        (config_.high_load_mixed_prefill_chunk_size % kPageSize) != 0) {
        throw std::invalid_argument(
            "Scheduler: high_load_mixed_prefill_chunk_size must be 0 or a positive multiple of kPageSize (64)");
    }
    if (config_.high_load_decode_threshold <= 0) {
        throw std::invalid_argument("Scheduler: high_load_decode_threshold must be positive");
    }
    if (config_.min_uncached_prompt_split_tokens < 0) {
        throw std::invalid_argument(
            "Scheduler: min_uncached_prompt_split_tokens must be non-negative");
    }
    if (config_.checkpoint_interval <= 0 || (config_.checkpoint_interval % kPageSize) != 0) {
        throw std::invalid_argument(
            "Scheduler: checkpoint_interval must be a positive multiple of kPageSize (64)");
    }
    if (config_.decode_priority_ratio <= 0) {
        throw std::invalid_argument("Scheduler: decode_priority_ratio must be positive");
    }
    if (config_.short_prefill_threshold < 0) {
        throw std::invalid_argument("Scheduler: short_prefill_threshold must be non-negative");
    }
    if (config_.reserve_pages_per_running < 0) {
        throw std::invalid_argument("Scheduler: reserve_pages_per_running must be non-negative");
    }
    if (config_.default_spec_width <= 0 || config_.high_batch_spec_width <= 0) {
        throw std::invalid_argument("Scheduler: speculative widths must be positive");
    }
}

std::uint64_t Scheduler::submit_request(RequestSpec spec) {
    if (spec.prompt_tokens.empty()) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "Scheduler::submit_request: prompt_tokens must not be empty");
    }
    const std::size_t full_pages =
        spec.prompt_tokens.size() / static_cast<std::size_t>(kPageSize);
    if (!spec.page_vision_hashes.empty() && spec.page_vision_hashes.size() < full_pages) {
        throw RequestError(RequestErrorKind::InvalidRequest,
                           "Scheduler::submit_request: page_vision_hashes smaller than page count");
    }
    if (static_cast<int>(waiting_.size()) >= config_.max_pending) {
        throw RequestError(RequestErrorKind::Overloaded,
                           "Scheduler::submit_request: waiting queue full");
    }

    const std::uint64_t id = (spec.request_id != 0) ? spec.request_id : next_request_id_++;
    if (id >= next_request_id_) {
        next_request_id_ = id + 1;
    }

    PendingRequest pending;
    pending.request_id = id;
    pending.original_prompt_tokens = static_cast<std::uint32_t>(spec.prompt_tokens.size());
    pending.prompt_tokens = std::move(spec.prompt_tokens);
    pending.page_vision_hashes = std::move(spec.page_vision_hashes);
    pending.max_new_tokens = spec.max_new_tokens;
    pending.sampling = spec.sampling;
    pending.loop = spec.loop.normalized();
    pending.stop_tokens = std::move(spec.stop_tokens);
    pending.allow_prefix_reuse = spec.allow_prefix_reuse;
    pending.enable_dflash = spec.enable_dflash;
    pending.rope_delta = spec.rope_delta;
    pending.has_vision = spec.has_vision || !pending.page_vision_hashes.empty();

    waiting_.push_back(std::move(pending));
    ++metrics_.submitted_requests;
    return id;
}

void Scheduler::release_waiting_request(std::deque<PendingRequest>::iterator it, FinishReason reason) {
    CompletedRequestInfo info;
    info.request_id = it->request_id;
    info.finish_reason = reason;
    info.prompt_tokens = it->original_prompt_tokens;
    info.matched_prefix_tokens = it->initial_matched_tokens;
    info.generated_tokens = std::move(it->generated_tokens);
    completed_.push_back(std::move(info));
    waiting_.erase(it);
}

bool Scheduler::cancel_request(std::uint64_t request_id) {
    // Immediate removal if still waiting.
    for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
        if (it->request_id == request_id) {
            release_waiting_request(it, FinishReason::Cancelled);
            ++metrics_.cancelled_requests;
            return true;
        }
    }

    const auto it = running_.find(request_id);
    if (it != running_.end()) {
        it->second.cancelled = true;
        return true;
    }
    return false;
}

void Scheduler::erase_from_phase_list(std::uint64_t request_id) {
    prefilling_.erase(std::remove(prefilling_.begin(), prefilling_.end(), request_id),
                      prefilling_.end());
    decoding_.erase(std::remove(decoding_.begin(), decoding_.end(), request_id), decoding_.end());
}

void Scheduler::release_running_request(std::uint64_t request_id, FinishReason reason) {
    const auto it = running_.find(request_id);
    if (it == running_.end()) {
        return;
    }
    RunningRequest req = std::move(it->second);
    running_.erase(it);
    erase_from_phase_list(request_id);

    // If an in-flight checkpoint slot was never committed, return it cleanly.
    if (req.in_flight_save_ckpt >= 0) {
        gdn_pool_.free(req.in_flight_save_ckpt);
        req.in_flight_save_ckpt = -1;
    }
    if (req.locked_node_id != kInvalidNodeId) {
        radix_.unlock_path(req.locked_node_id);
        req.locked_node_id = kInvalidNodeId;
    }
    kv_alloc_.decref_many(req.allocated_pages);
    req.allocated_pages.clear();
    req.block_table.clear();
    if (req.active_slot >= 0) {
        active_pool_.free(req.active_slot);
        req.active_slot = -1;
    }

    CompletedRequestInfo info;
    info.request_id = req.request_id;
    info.finish_reason = reason;
    info.prompt_tokens = req.original_prompt_tokens;
    info.matched_prefix_tokens = req.initial_matched_tokens;
    info.generated_tokens = std::move(req.generated_tokens);
    completed_.push_back(std::move(info));

    if (reason == FinishReason::Cancelled) {
        ++metrics_.cancelled_requests;
    } else if (reason == FinishReason::ContextCapacity) {
        ++metrics_.context_capacity_aborts;
    } else {
        ++metrics_.completed_requests;
    }
}

void Scheduler::reap_cancelled() {
    std::vector<std::uint64_t> to_reap;
    for (const auto& [id, req] : running_) {
        if (req.cancelled) {
            to_reap.push_back(id);
        }
    }
    for (std::uint64_t id : to_reap) {
        release_running_request(id, FinishReason::Cancelled);
    }
}

void Scheduler::admit_waiting() {
    while (static_cast<int>(running_.size()) < config_.max_running && !waiting_.empty()) {
        if (active_pool_.free_slots() == 0) {
            break;
        }
        PendingRequest& pending = waiting_.front();

        MatchResult match;
        if (pending.allow_prefix_reuse) {
            // Reserve the last prompt token so at least 1 token is always prefilled for logits.
            // Delay recording metrics until admission actually succeeds.
            match = radix_.match_prefix(pending.prompt_tokens, pending.page_vision_hashes,
                                        /*reserve_last_token=*/true, /*record_metrics=*/false,
                                        pending.loop.cache_key());
        }

        const std::uint32_t prompt_len = static_cast<std::uint32_t>(pending.prompt_tokens.size());
        const std::uint32_t remaining = prompt_len - match.matched_tokens;
        const bool is_short =
            config_.short_prefill_threshold > 0 &&
            remaining <= static_cast<std::uint32_t>(config_.short_prefill_threshold);
        const std::uint32_t admit_chunk_cap =
            is_short ? static_cast<std::uint32_t>(config_.prefill_chunk_size)
                     : effective_long_prefill_chunk_size();
        const std::uint32_t first_chunk = std::min<std::uint32_t>(remaining, admit_chunk_cap);
        const std::size_t matched_pages =
            match.matched_tokens / static_cast<std::size_t>(kPageSize);
        const std::size_t target_pages =
            (static_cast<std::size_t>(match.matched_tokens) + first_chunk +
             static_cast<std::size_t>(kPageSize) - 1u) /
            static_cast<std::size_t>(kPageSize);
        const std::size_t first_chunk_pages =
            (target_pages > matched_pages) ? (target_pages - matched_pages) : 0u;
        const std::size_t headroom =
            running_.empty()
                ? 0u
                : static_cast<std::size_t>(config_.reserve_pages_per_running);
        const std::size_t required_free = first_chunk_pages + headroom;

        if (kv_alloc_.free_pages() < required_free) {
            radix_.evict_kv_pages(required_free);
        }
        if (kv_alloc_.free_pages() < required_free) {
            if (match.locked_node_id != kInvalidNodeId) {
                radix_.unlock_path(match.locked_node_id);
            }
            if (running_.empty()) {
                // Eviction exhausted the available pages and no running owner can release more.
                release_waiting_request(waiting_.begin(), FinishReason::ContextCapacity);
                ++metrics_.context_capacity_aborts;
                continue;
            }
            break;
        }

        const std::int32_t active_slot = active_pool_.alloc();
        if (active_slot < 0) {
            if (match.locked_node_id != kInvalidNodeId) {
                radix_.unlock_path(match.locked_node_id);
            }
            break;
        }

        // Record prefix cache metrics once per original request admission (not double-counted on
        // preemption resume).
        if (!pending.resumed_from_preemption) {
            radix_.record_match_metrics(pending.original_prompt_tokens, match.matched_tokens);
            pending.initial_matched_tokens = match.matched_tokens;
        }

        RunningRequest req;
        req.request_id = pending.request_id;
        req.active_slot = active_slot;
        req.locked_node_id = match.locked_node_id;
        req.original_prompt_tokens = pending.original_prompt_tokens;
        req.max_new_tokens = pending.max_new_tokens;
        req.sampling = pending.sampling;
        req.loop = pending.loop;
        req.stop_tokens = std::move(pending.stop_tokens);
        req.allow_prefix_reuse = pending.allow_prefix_reuse;
        req.enable_dflash = pending.enable_dflash;
        req.rope_delta = pending.rope_delta;
        req.has_vision = pending.has_vision;
        req.prompt_tokens = std::move(pending.prompt_tokens);
        req.page_vision_hashes = std::move(pending.page_vision_hashes);
        req.all_tokens = req.prompt_tokens;
        req.generated_tokens = std::move(pending.generated_tokens);
        req.matched_tokens = match.matched_tokens;
        req.initial_matched_tokens = pending.initial_matched_tokens;
        req.prefill_pos = match.matched_tokens;
        req.pos = match.matched_tokens;
        req.committed_tokens = match.matched_tokens;
        req.last_ckpt_pos = match.matched_tokens;
        req.block_table = std::move(match.matched_kv_pages);
        req.pending_restore_ckpt = match.gdn_ckpt_slot;
        req.needs_full_block_table_sync = true;
        req.admit_seq = ++admit_clock_;

        const std::uint64_t req_id = req.request_id;
        waiting_.pop_front();
        running_.emplace(req_id, std::move(req));
        prefilling_.push_back(req_id);
    }
}

std::uint32_t Scheduler::effective_long_prefill_chunk_size() const noexcept {
    std::uint32_t limit = static_cast<std::uint32_t>(config_.prefill_chunk_size);
    if (!decoding_.empty()) {
        if (static_cast<int>(decoding_.size()) >= config_.high_load_decode_threshold &&
            config_.high_load_mixed_prefill_chunk_size > 0) {
            limit = std::min<std::uint32_t>(
                limit, static_cast<std::uint32_t>(config_.high_load_mixed_prefill_chunk_size));
        } else if (config_.mixed_prefill_chunk_size > 0) {
            limit = std::min<std::uint32_t>(
                limit, static_cast<std::uint32_t>(config_.mixed_prefill_chunk_size));
        }
    }
    return limit;
}

std::int32_t Scheduler::alloc_ckpt_slot_with_eviction() {
    if (gdn_pool_.free_slots() == 0) {
        radix_.evict_gdn_checkpoints(1);
    }
    return gdn_pool_.alloc();
}

bool Scheduler::commit_segment_to_radix(RunningRequest& req, std::uint32_t end_pos,
                                        std::int32_t ckpt_slot, bool attach_dflash_tip,
                                        std::int32_t* out_tip_slot) {
    if (out_tip_slot != nullptr) {
        *out_tip_slot = -1;
    }
    if (ckpt_slot < 0) {
        return false;
    }
    if (end_pos < req.committed_tokens ||
        (end_pos % static_cast<std::uint32_t>(kPageSize)) != 0 ||
        end_pos > req.all_tokens.size()) {
        gdn_pool_.free(ckpt_slot);
        return false;
    }

    const std::size_t start_page = req.committed_tokens / static_cast<std::size_t>(kPageSize);
    const std::size_t end_page = end_pos / static_cast<std::size_t>(kPageSize);
    const std::size_t num_pages = end_page - start_page;

    const auto tok_span = std::span<const TokenId>(req.all_tokens)
                              .subspan(req.committed_tokens, end_pos - req.committed_tokens);
    const auto page_span =
        std::span<const std::int32_t>(req.block_table).subspan(start_page, num_pages);

    std::vector<std::uint64_t> vhashes;
    if (!req.page_vision_hashes.empty() && num_pages > 0) {
        vhashes.resize(num_pages, 0ULL);
        for (std::size_t p = 0; p < num_pages; ++p) {
            const std::size_t abs_p = start_page + p;
            if (abs_p < req.page_vision_hashes.size()) {
                vhashes[p] = req.page_vision_hashes[abs_p];
            }
        }
    }

    const RadixNodeId parent =
        (req.locked_node_id == kInvalidNodeId) ? radix_.root_id() : req.locked_node_id;
    const RadixNodeId new_node = radix_.insert_or_attach(parent, tok_span, page_span, ckpt_slot,
                                                         vhashes, req.loop.cache_key());

    if (new_node != req.locked_node_id) {
        radix_.lock_path(new_node);
        if (req.locked_node_id != kInvalidNodeId) {
            radix_.unlock_path(req.locked_node_id);
        }
        req.locked_node_id = new_node;
    }
    req.committed_tokens = end_pos;
    req.last_ckpt_pos = end_pos;

    const bool retained = gdn_pool_.is_allocated(ckpt_slot);
    if (attach_dflash_tip && req.enable_dflash && retained) {
        const RadixNode* node = radix_.find_node(new_node);
        if (node != nullptr && node->is_leaf()) {
            const std::int32_t tip = dflash_tips_.allocate_or_replace(new_node);
            if (out_tip_slot != nullptr) {
                *out_tip_slot = tip;
            }
        }
    }
    return retained;
}

void Scheduler::preempt_request(std::uint64_t victim_id, StepPlan* active_decode_plan) {
    const auto it = running_.find(victim_id);
    if (it == running_.end()) {
        return;
    }
    RunningRequest req = std::move(it->second);
    running_.erase(it);
    erase_from_phase_list(victim_id);

    // If this victim was already placed in the current DecodeBatch plan, strip it out.
    if (active_decode_plan != nullptr) {
        active_decode_plan->decode_entries.erase(
            std::remove_if(active_decode_plan->decode_entries.begin(),
                           active_decode_plan->decode_entries.end(),
                           [victim_id](const StepPlan::DecodeEntry& e) {
                               return e.request_id == victim_id;
                           }),
            active_decode_plan->decode_entries.end());
        active_decode_plan->pre_ops.erase(
            std::remove_if(active_decode_plan->pre_ops.begin(), active_decode_plan->pre_ops.end(),
                           [slot = req.active_slot](const StepPlan::CheckpointOp& op) {
                               return op.active_slot == slot;
                           }),
            active_decode_plan->pre_ops.end());
    }

    if (req.in_flight_save_ckpt >= 0) {
        gdn_pool_.free(req.in_flight_save_ckpt);
        req.in_flight_save_ckpt = -1;
    }

    // Unlock committed Radix prefix (keeping it cached in RadixTree so victim can resume fast!).
    if (req.locked_node_id != kInvalidNodeId) {
        radix_.unlock_path(req.locked_node_id);
        req.locked_node_id = kInvalidNodeId;
    }

    // Free uncommitted/active KV pages and active slot.
    kv_alloc_.decref_many(req.allocated_pages);
    req.allocated_pages.clear();
    req.block_table.clear();
    if (req.active_slot >= 0) {
        active_pool_.free(req.active_slot);
        req.active_slot = -1;
    }

    // Re-queue at front of waiting_ so it resumes promptly with all tokens generated so far.
    PendingRequest resumed;
    resumed.request_id = req.request_id;
    resumed.prompt_tokens = std::move(req.all_tokens);
    resumed.page_vision_hashes = std::move(req.page_vision_hashes);
    if (!resumed.page_vision_hashes.empty()) {
        resumed.page_vision_hashes.resize((resumed.prompt_tokens.size() + kPageSize - 1) / kPageSize, 0);
    }
    resumed.original_prompt_tokens = req.original_prompt_tokens;
    resumed.max_new_tokens = req.max_new_tokens;
    resumed.sampling = req.sampling;
    resumed.loop = req.loop;
    resumed.stop_tokens = std::move(req.stop_tokens);
    resumed.allow_prefix_reuse = req.allow_prefix_reuse;
    resumed.enable_dflash = req.enable_dflash;
    resumed.rope_delta = req.rope_delta;
    resumed.has_vision = req.has_vision;
    resumed.generated_tokens = std::move(req.generated_tokens);
    resumed.resumed_from_preemption = true;
    resumed.initial_matched_tokens = req.initial_matched_tokens;

    waiting_.push_front(std::move(resumed));
    ++metrics_.preemptions_total;
}

bool Scheduler::preempt_victim(std::uint64_t protected_request_id, StepPlan* active_decode_plan) {
    // Prefer preempting the newest/lowest-progress prefilling request first, then newest/lowest-
    // progress decoding request (excluding the protected requester).
    std::uint64_t victim_id = 0;
    std::uint64_t best_admit_seq = 0;
    std::size_t min_progress = std::numeric_limits<std::size_t>::max();
    bool victim_is_prefill = false;

    for (const auto& [id, req] : running_) {
        if (id == protected_request_id) {
            continue;
        }
        const bool is_prefill = !req.is_decoding;
        const std::size_t progress =
            req.is_decoding ? req.generated_tokens.size() : static_cast<std::size_t>(req.prefill_pos);
        if (victim_id == 0 || (is_prefill && !victim_is_prefill) ||
            (is_prefill == victim_is_prefill &&
             (req.admit_seq > best_admit_seq ||
              (req.admit_seq == best_admit_seq && progress < min_progress)))) {
            victim_id = id;
            victim_is_prefill = is_prefill;
            best_admit_seq = req.admit_seq;
            min_progress = progress;
        }
    }

    if (victim_id == 0) {
        return false;
    }
    preempt_request(victim_id, active_decode_plan);
    return true;
}

bool Scheduler::ensure_kv_pages_for_request(RunningRequest& requester, std::size_t needed,
                                            StepPlan* active_decode_plan) {
    if (needed == 0 || kv_alloc_.free_pages() >= needed) {
        return true;
    }
    radix_.evict_kv_pages(needed);
    while (kv_alloc_.free_pages() < needed) {
        if (!preempt_victim(requester.request_id, active_decode_plan)) {
            return false;
        }
        if (kv_alloc_.free_pages() < needed) {
            radix_.evict_kv_pages(needed);
        }
    }
    return kv_alloc_.free_pages() >= needed;
}

StepPlan Scheduler::build_prefill_step() {
    while (!prefilling_.empty() && running_.find(prefilling_.front()) == running_.end()) {
        prefilling_.pop_front();
    }
    if (prefilling_.empty()) {
        StepPlan idle;
        idle.kind = StepPlan::Kind::Idle;
        idle.step_id = ++step_id_;
        ++metrics_.idle_steps;
        return idle;
    }

    const std::uint32_t interval = static_cast<std::uint32_t>(config_.checkpoint_interval);
    const std::uint32_t full_chunk_cap = static_cast<std::uint32_t>(config_.prefill_chunk_size);
    const std::uint32_t long_chunk_cap = effective_long_prefill_chunk_size();
    struct ChunkBounds {
        std::uint32_t start_pos = 0;
        std::uint32_t remaining = 0;
        std::uint32_t chunk_len = 0;
        std::uint32_t end_pos = 0;
        std::uint32_t aligned_prompt_end = 0;
        std::uint32_t pre_prompt_end_ckpt = 0;
        bool is_final = false;
        std::size_t current_pages = 0;
        std::size_t target_pages = 0;
        std::size_t needed_pages = 0;
    };
    auto compute_bounds = [&](const RunningRequest& req,
                              std::uint32_t chunk_cap) -> ChunkBounds {
        ChunkBounds b;
        const std::uint32_t prompt_len = static_cast<std::uint32_t>(req.prompt_tokens.size());
        const std::uint32_t total_uncached =
            (prompt_len > req.matched_tokens) ? (prompt_len - req.matched_tokens) : 0u;
        b.start_pos = req.prefill_pos;
        b.remaining = prompt_len - b.start_pos;
        b.aligned_prompt_end = (prompt_len / static_cast<std::uint32_t>(kPageSize)) *
                               static_cast<std::uint32_t>(kPageSize);
        const bool allow_prompt_split =
            req.allow_prefix_reuse &&
            prompt_len >= static_cast<std::uint32_t>(config_.min_prompt_split_tokens) &&
            total_uncached >= static_cast<std::uint32_t>(config_.min_uncached_prompt_split_tokens);
        b.pre_prompt_end_ckpt =
            (allow_prompt_split &&
             b.aligned_prompt_end >= 2u * static_cast<std::uint32_t>(kPageSize) &&
             (b.aligned_prompt_end - static_cast<std::uint32_t>(kPageSize)) > req.matched_tokens)
                ? (b.aligned_prompt_end - static_cast<std::uint32_t>(kPageSize))
                : 0u;

        b.chunk_len = std::min<std::uint32_t>(b.remaining, chunk_cap);
        const std::uint32_t next_ckpt_boundary = ((b.start_pos / interval) + 1u) * interval;
        if (b.start_pos + b.chunk_len > next_ckpt_boundary) {
            b.chunk_len = next_ckpt_boundary - b.start_pos;
        }
        if (b.pre_prompt_end_ckpt > 0 && b.start_pos < b.pre_prompt_end_ckpt &&
            b.start_pos + b.chunk_len > b.pre_prompt_end_ckpt) {
            b.chunk_len = b.pre_prompt_end_ckpt - b.start_pos;
        }
        if (allow_prompt_split && b.start_pos < b.aligned_prompt_end &&
            b.start_pos + b.chunk_len > b.aligned_prompt_end &&
            b.aligned_prompt_end < prompt_len) {
            b.chunk_len = b.aligned_prompt_end - b.start_pos;
        }
        b.end_pos = b.start_pos + b.chunk_len;
        b.is_final = (b.end_pos == prompt_len);
        b.current_pages = req.block_table.size();
        b.target_pages =
            (static_cast<std::size_t>(b.end_pos) + static_cast<std::size_t>(kPageSize) - 1u) /
            static_cast<std::size_t>(kPageSize);
        b.needed_pages =
            (b.target_pages > b.current_pages) ? (b.target_pages - b.current_pages) : 0u;
        return b;
    };

    auto is_short_packable = [&](const RunningRequest& req, const ChunkBounds& b) -> bool {
        return !req.has_vision && req.page_vision_hashes.empty() && req.rope_delta == 0 &&
               b.remaining > 0u && b.remaining <= kPackedShortPrefillMaxTokens && b.is_final;
    };

    auto populate_chunk_plan = [&](RunningRequest& req, const ChunkBounds& b,
                                   std::vector<std::int32_t> delta_pages,
                                   StepPlan& plan) -> StepPlan::PrefillChunkPlan {
        StepPlan::PrefillChunkPlan cp;
        if (req.pending_restore_ckpt >= 0) {
            plan.pre_ops.push_back(StepPlan::CheckpointOp{
                StepPlan::CheckpointOp::Restore,
                req.active_slot,
                req.pending_restore_ckpt,
                dflash_tips_.lookup(req.locked_node_id),
                req.loop.depth,
            });
            req.pending_restore_ckpt = -1;
        } else if (b.start_pos == 0 && !req.has_run_any_step) {
            cp.reset_active_slot = true;
        }

        const bool at_aligned_boundary = (b.end_pos % static_cast<std::uint32_t>(kPageSize)) == 0;
        const bool reached_interval = (b.end_pos - req.last_ckpt_pos) >= interval;
        const bool at_pre_prompt_end =
            (b.pre_prompt_end_ckpt > 0 && b.end_pos == b.pre_prompt_end_ckpt);
        const bool at_aligned_prompt_end = (b.end_pos == b.aligned_prompt_end && b.end_pos > 0);
        if (req.allow_prefix_reuse && at_aligned_boundary && b.end_pos > req.last_ckpt_pos &&
            (reached_interval || at_pre_prompt_end || at_aligned_prompt_end)) {
            const std::int32_t ckpt_slot = alloc_ckpt_slot_with_eviction();
            if (ckpt_slot >= 0) {
                plan.post_ops.push_back(StepPlan::CheckpointOp{
                    StepPlan::CheckpointOp::Save,
                    req.active_slot,
                    ckpt_slot,
                    -1,
                    req.loop.depth,
                });
                req.in_flight_save_ckpt = ckpt_slot;
                req.in_flight_save_pos = b.end_pos;
            }
        }

        cp.active_slot = req.active_slot;
        cp.request_id = req.request_id;
        cp.start_pos = b.start_pos;
        cp.tokens.assign(
            req.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(b.start_pos),
            req.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(b.end_pos));

        const std::size_t chunk_first_page = b.start_pos / static_cast<std::size_t>(kPageSize);
        cp.kv_pages_for_chunk.assign(
            req.block_table.begin() + static_cast<std::ptrdiff_t>(chunk_first_page),
            req.block_table.begin() + static_cast<std::ptrdiff_t>(b.target_pages));

        if (req.needs_full_block_table_sync) {
            cp.block_table_offset = 0;
            cp.block_table_delta = req.block_table;
        } else {
            cp.block_table_offset = static_cast<std::uint32_t>(b.current_pages);
            cp.block_table_delta = std::move(delta_pages);
        }

        cp.is_final_chunk = b.is_final;
        if (b.is_final && req.sampling.repetition_penalty != 1.0F) {
            cp.repetition_prompt.assign(req.prompt_tokens.begin(),
                                        req.prompt_tokens.begin() + req.original_prompt_tokens);
        }
        if (b.is_final && (req.sampling.presence_penalty != 0 || req.sampling.frequency_penalty != 0 ||
                           req.sampling.repetition_penalty != 1.0F)) {
            cp.penalty_history = req.generated_tokens;
        }
        cp.history_prev1 =
            (b.start_pos >= 1u) ? req.prompt_tokens[b.start_pos - 1u] : dims::kEosToken;
        cp.history_prev2 =
            (b.start_pos >= 2u) ? req.prompt_tokens[b.start_pos - 2u] : dims::kEosToken;
        cp.rope_delta = req.rope_delta;
        cp.enable_dflash = req.enable_dflash;
        cp.sampling = req.sampling;
        cp.loop = req.loop;

        req.in_flight_end_pos = b.end_pos;
        req.in_flight_final_chunk = b.is_final;
        return cp;
    };

    // Packed Multi-Request Short Prefill: when >= 2 text-only short prefilling requests are ready
    // (each remaining <= 512, finishing in one chunk, cumulative tokens <= full_chunk_cap,
    // max 32 requests), pack all of them into one StepPlan::Kind::PrefillBatch!
    // Never shrink this cap by mixed_prefill_chunk_size: adaptive chunk shrinking is only for
    // multi-chunk long prefills; capping short PrefillBatch shatters c=16/24 burst waves into
    // multiple forward passes and hurts both TTFT and aggregate throughput.
    {
        const std::uint32_t batch_token_cap = full_chunk_cap;
        const auto front_it = running_.find(prefilling_.front());
        if (front_it != running_.end()) {
            const ChunkBounds front_b = compute_bounds(front_it->second, full_chunk_cap);
            if (is_short_packable(front_it->second, front_b)) {
                struct BatchCandidate {
                    std::uint64_t req_id = 0;
                    ChunkBounds bounds{};
                };
                std::vector<BatchCandidate> candidates;
                candidates.reserve(kPackedShortPrefillMaxReqs);
                std::uint32_t total_tokens = 0;
                std::size_t total_needed_pages = 0;
                const std::uint64_t front_loop_key = front_it->second.loop.cache_key();
                for (std::uint64_t cid : prefilling_) {
                    auto cit = running_.find(cid);
                    if (cit == running_.end()) continue;
                    if (cit->second.loop.cache_key() != front_loop_key) continue;
                    const ChunkBounds cb = compute_bounds(cit->second, full_chunk_cap);
                    if (!is_short_packable(cit->second, cb)) continue;
                    if (candidates.size() >= kPackedShortPrefillMaxReqs) break;
                    if (total_tokens + cb.chunk_len > batch_token_cap) {
                        continue;
                    }
                    total_tokens += cb.chunk_len;
                    total_needed_pages += cb.needed_pages;
                    candidates.push_back(BatchCandidate{cid, cb});
                }
                if (candidates.size() >= 2u) {
                    if (kv_alloc_.free_pages() < total_needed_pages) {
                        radix_.evict_kv_pages(total_needed_pages);
                    }
                    const std::size_t avail_pages = kv_alloc_.free_pages();
                    std::size_t fit_count = 0;
                    std::size_t used_pages = 0;
                    for (const auto& c : candidates) {
                        if (used_pages + c.bounds.needed_pages > avail_pages) break;
                        used_pages += c.bounds.needed_pages;
                        ++fit_count;
                    }
                    if (fit_count >= 2u) {
                        candidates.resize(fit_count);
                        StepPlan plan;
                        plan.kind = StepPlan::Kind::PrefillBatch;
                        plan.step_id = ++step_id_;
                        plan.prefill_batch.reserve(candidates.size());
                        in_flight_prefill_batch_reqs_.clear();
                        in_flight_prefill_batch_reqs_.reserve(candidates.size());

                        for (const auto& c : candidates) {
                            RunningRequest& req = running_.at(c.req_id);
                            std::vector<std::int32_t> delta_pages;
                            if (c.bounds.needed_pages > 0) {
                                if (!kv_alloc_.alloc_n(c.bounds.needed_pages, delta_pages)) {
                                    throw std::logic_error(
                                        "Scheduler::build_prefill_step: batch alloc_n failed");
                                }
                                req.block_table.insert(req.block_table.end(), delta_pages.begin(),
                                                       delta_pages.end());
                                req.allocated_pages.insert(req.allocated_pages.end(),
                                                           delta_pages.begin(), delta_pages.end());
                            }
                            plan.prefill_batch.push_back(
                                populate_chunk_plan(req, c.bounds, std::move(delta_pages), plan));
                            in_flight_prefill_batch_reqs_.push_back(req.request_id);
                        }

                        step_in_flight_ = true;
                        in_flight_kind_ = StepPlan::Kind::PrefillBatch;
                        in_flight_prefill_req_ = 0;
                        ++metrics_.prefill_steps;
                        return plan;
                    }
                }
            }
        }
    }

    while (!prefilling_.empty()) {
        const std::uint64_t req_id = prefilling_.front();
        auto it = running_.find(req_id);
        if (it == running_.end()) {
            prefilling_.pop_front();
            continue;
        }
        RunningRequest& req = it->second;
        const std::uint32_t prompt_len = static_cast<std::uint32_t>(req.prompt_tokens.size());
        const std::uint32_t total_uncached =
            (prompt_len > req.matched_tokens) ? (prompt_len - req.matched_tokens) : 0u;
        const bool is_short =
            config_.short_prefill_threshold > 0 &&
            total_uncached <= static_cast<std::uint32_t>(config_.short_prefill_threshold);
        const ChunkBounds b = compute_bounds(req, is_short ? full_chunk_cap : long_chunk_cap);

        if (!ensure_kv_pages_for_request(req, b.needed_pages, nullptr)) {
            // Single request exceeded physical KV pool capacity.
            release_running_request(req_id, FinishReason::ContextCapacity);
            continue;
        }

        std::vector<std::int32_t> delta_pages;
        if (b.needed_pages > 0) {
            if (!kv_alloc_.alloc_n(b.needed_pages, delta_pages)) {
                throw std::logic_error("Scheduler::build_prefill_step: alloc_n failed unexpectedly");
            }
            req.block_table.insert(req.block_table.end(), delta_pages.begin(), delta_pages.end());
            req.allocated_pages.insert(req.allocated_pages.end(), delta_pages.begin(),
                                       delta_pages.end());
        }

        StepPlan plan;
        plan.kind = StepPlan::Kind::PrefillChunk;
        plan.step_id = ++step_id_;
        plan.prefill = populate_chunk_plan(req, b, std::move(delta_pages), plan);

        step_in_flight_ = true;
        in_flight_kind_ = StepPlan::Kind::PrefillChunk;
        in_flight_prefill_req_ = req.request_id;
        ++metrics_.prefill_steps;
        return plan;
    }

    StepPlan idle;
    idle.kind = StepPlan::Kind::Idle;
    idle.step_id = ++step_id_;
    ++metrics_.idle_steps;
    return idle;
}

StepPlan Scheduler::build_decode_step() {
    StepPlan plan;
    plan.kind = StepPlan::Kind::DecodeBatch;
    plan.step_id = ++step_id_;

    const int active_dec = static_cast<int>(decoding_.size());
    const int batch_spec_width = select_batch_spec_width(active_dec, config_.default_spec_width);
    const std::uint32_t interval = static_cast<std::uint32_t>(config_.checkpoint_interval);

    // Snapshot candidate IDs because preemption may remove another request from decoding_.
    const std::vector<std::uint64_t> candidates = decoding_;
    in_flight_decode_reqs_.clear();

    // Phase 1: Ensure KV page capacity (evicting / preempting if needed) and allocate delta pages
    // BEFORE emitting any periodic CheckpointOp::Save into plan.pre_ops, so preemption can never
    // orphan a committed checkpoint op.
    struct PlannedDecode {
        std::uint64_t request_id = 0;
        int spec_width = 1;
        std::uint32_t block_table_offset = 0;
        std::vector<std::int32_t> delta_pages;
    };
    std::vector<PlannedDecode> planned;
    planned.reserve(candidates.size());

    for (std::uint64_t req_id : candidates) {
        auto it = running_.find(req_id);
        if (it == running_.end() || !it->second.is_decoding) {
            continue;
        }
        RunningRequest& req = it->second;

        // Clamp spec_width so we land cleanly on the next checkpoint_interval boundary when close
        // and never overshoot max_new_tokens or per-request cap (e.g., thinking budget / control).
        int spec_width = req.enable_dflash ? batch_spec_width : 1;
        if (req.max_spec_width_override > 0) {
            spec_width = std::min(spec_width, req.max_spec_width_override);
        }
        if (req.max_new_tokens > 0) {
            const std::uint32_t rem_out =
                (req.max_new_tokens > req.generated_tokens.size())
                    ? (req.max_new_tokens - static_cast<std::uint32_t>(req.generated_tokens.size()))
                    : 1u;
            spec_width = std::min<int>(spec_width, static_cast<int>(rem_out));
        }
        const std::uint32_t next_ckpt = ((req.pos / interval) + 1u) * interval;
        if (req.allow_prefix_reuse && req.pos + static_cast<std::uint32_t>(spec_width) > next_ckpt) {
            spec_width = static_cast<int>(next_ckpt - req.pos);
        }
        if (spec_width < 1) {
            spec_width = 1;
        }

        // BatchStepRunner coalesces mixed spec_widths into the active verify width <= batch_spec_width
        // (whenever context permits), so ensure KV pages cover the full coalesced span.
        const int batch_bucket_width = std::clamp(batch_spec_width, 1, 8);
        const int bucket_width       = std::clamp(spec_width, 1, 8);
        const bool fits_batch_bucket =
            (batch_spec_width > 1) &&
            (config_.max_context == 0u ||
             req.pos + static_cast<std::uint32_t>(batch_bucket_width) <= config_.max_context);
        const int alloc_bucket_width =
            fits_batch_bucket ? std::max(bucket_width, batch_bucket_width) : bucket_width;
        const std::size_t current_pages = req.block_table.size();
        const std::size_t max_end_pos =
            static_cast<std::size_t>(req.pos) + static_cast<std::size_t>(alloc_bucket_width);
        const std::size_t target_pages =
            (max_end_pos + static_cast<std::size_t>(kPageSize) - 1u) /
            static_cast<std::size_t>(kPageSize);
        const std::size_t needed_pages =
            (target_pages > current_pages) ? (target_pages - current_pages) : 0u;

        if (!ensure_kv_pages_for_request(req, needed_pages, &plan)) {
            release_running_request(req_id, FinishReason::ContextCapacity);
            continue;
        }

        // Re-fetch iterator after potential preemption mutations to running_.
        it = running_.find(req_id);
        if (it == running_.end()) {
            continue;
        }
        RunningRequest& live_req = it->second;

        std::vector<std::int32_t> delta_pages;
        if (needed_pages > 0) {
            if (!kv_alloc_.alloc_n(needed_pages, delta_pages)) {
                throw std::logic_error("Scheduler::build_decode_step: alloc_n failed unexpectedly");
            }
            live_req.block_table.insert(live_req.block_table.end(), delta_pages.begin(),
                                        delta_pages.end());
            live_req.allocated_pages.insert(live_req.allocated_pages.end(), delta_pages.begin(),
                                            delta_pages.end());
        }

        planned.push_back(PlannedDecode{
            live_req.request_id,
            spec_width,
            static_cast<std::uint32_t>(current_pages),
            std::move(delta_pages),
        });
    }

    // Phase 2: Build DecodeEntry list and emit periodic Level-3 checkpoint saves for all
    // surviving requests (none of which can be preempted now).
    for (auto& p : planned) {
        auto it = running_.find(p.request_id);
        if (it == running_.end() || !it->second.is_decoding) {
            // Victim was preempted later in Phase 1; its allocated_pages were already freed.
            continue;
        }
        RunningRequest& live_req = it->second;

        if (live_req.allow_prefix_reuse && live_req.pos > live_req.last_ckpt_pos &&
            (live_req.pos % static_cast<std::uint32_t>(kPageSize)) == 0 &&
            ((live_req.pos % interval) == 0 ||
             (live_req.pos - live_req.last_ckpt_pos) >= interval)) {
            const std::int32_t ckpt_slot = alloc_ckpt_slot_with_eviction();
            if (ckpt_slot >= 0) {
                if (commit_segment_to_radix(live_req, live_req.pos, ckpt_slot,
                                            /*attach_dflash_tip=*/false, nullptr)) {
                    plan.pre_ops.push_back(StepPlan::CheckpointOp{
                        StepPlan::CheckpointOp::Save,
                        live_req.active_slot,
                        ckpt_slot,
                        -1,
                        live_req.loop.depth,
                    });
                }
            }
        }

        StepPlan::DecodeEntry entry;
        entry.active_slot = live_req.active_slot;
        entry.request_id = live_req.request_id;
        entry.pos = live_req.pos;
        entry.last_token = live_req.last_token;
        entry.spec_width = p.spec_width;
        entry.block_table_offset = p.block_table_offset;
        entry.kv_pages_delta = std::move(p.delta_pages);
        entry.sampling = live_req.sampling;
        entry.loop = live_req.loop;
        entry.enable_dflash = live_req.enable_dflash && (batch_spec_width > 1);
        if (++decode_seq_counter_ == 0u) {
            decode_seq_counter_ = 1u;
        }
        entry.seq_step = decode_seq_counter_;
        entry.rope_delta = live_req.rope_delta;

        plan.decode_entries.push_back(std::move(entry));
    }

    if (plan.decode_entries.empty()) {
        plan.kind = StepPlan::Kind::Idle;
        plan.pre_ops.clear();
        plan.post_ops.clear();
        ++metrics_.idle_steps;
        return plan;
    }

    for (const auto& entry : plan.decode_entries) {
        in_flight_decode_reqs_.push_back(entry.request_id);
    }
    step_in_flight_ = true;
    in_flight_kind_ = StepPlan::Kind::DecodeBatch;
    ++metrics_.decode_steps;
    return plan;
}

StepPlan Scheduler::next_step() {
    if (step_in_flight_) {
        throw std::logic_error(
            "Scheduler::next_step: previous step still in flight; call finish_* first");
    }

    reap_cancelled();
    admit_waiting();

    if (decoding_.empty() && prefilling_.empty()) {
        StepPlan idle;
        idle.kind = StepPlan::Kind::Idle;
        idle.step_id = ++step_id_;
        ++metrics_.idle_steps;
        return idle;
    }

    if (!decoding_.empty() && prefilling_.empty()) {
        consecutive_decode_steps_ = 0;
        return build_decode_step();
    }

    // Short-Prompt Fast Admission: run BEFORE the decoding_.empty() check so newly arrived short
    // prompts (or warm prefix hits) preempt an active multi-chunk long cold prefill (e.g. 128K)
    // on the very next chunk boundary (~0.3 s) even when no request is decoding yet, pack together
    // into PrefillBatch, and start decoding immediately while the long prefill interleaves 2:1.
    if (!prefilling_.empty() && config_.short_prefill_threshold > 0) {
        for (auto it = prefilling_.begin(); it != prefilling_.end(); ++it) {
            const auto rit = running_.find(*it);
            if (rit == running_.end()) continue;
            const RunningRequest& req = rit->second;
            const std::uint32_t prompt_len = static_cast<std::uint32_t>(req.prompt_tokens.size());
            const std::uint32_t total_uncached =
                (prompt_len > req.matched_tokens) ? (prompt_len - req.matched_tokens) : 0u;
            if (total_uncached <= static_cast<std::uint32_t>(config_.short_prefill_threshold)) {
                if (it != prefilling_.begin()) {
                    const std::uint64_t fast_id = *it;
                    prefilling_.erase(it);
                    prefilling_.push_front(fast_id);
                }
                return build_prefill_step();
            }
        }
    }

    if (decoding_.empty() && !prefilling_.empty()) {
        consecutive_decode_steps_ = 0;
        return build_prefill_step();
    }

    // Both decoding_ and prefilling_ are active: decode-priority interleaving.
    // Run `decode_priority_ratio` DecodeBatch steps per 1 PrefillChunk step so active decoding
    // streams never stall even during a 128K cold prefill.
    if (consecutive_decode_steps_ < config_.decode_priority_ratio) {
        ++consecutive_decode_steps_;
        return build_decode_step();
    }
    consecutive_decode_steps_ = 0;
    return build_prefill_step();
}

bool Scheduler::is_stop_token(const RunningRequest& req, TokenId tok) const noexcept {
    return std::find(req.stop_tokens.begin(), req.stop_tokens.end(), tok) != req.stop_tokens.end();
}

void Scheduler::commit_single_prefill_result(const PrefillChunkResult& result) {
    auto it = running_.find(result.request_id);
    if (it == running_.end()) {
        return;
    }
    RunningRequest& req = it->second;
    req.prefill_pos = req.in_flight_end_pos;
    req.pos = req.in_flight_end_pos;
    req.has_run_any_step = true;
    req.needs_full_block_table_sync = false;

    // Commit any checkpoint saved in this chunk's post_ops BEFORE checking cancellation so
    // completed chunk work is preserved in the Radix tree.
    if (req.in_flight_save_ckpt >= 0) {
        const std::int32_t ckpt = req.in_flight_save_ckpt;
        const std::uint32_t save_pos = req.in_flight_save_pos;
        req.in_flight_save_ckpt = -1;
        req.in_flight_save_pos = 0;
        commit_segment_to_radix(req, save_pos, ckpt, /*attach_dflash_tip=*/false, nullptr);
    }

    if (req.cancelled) {
        release_running_request(result.request_id, FinishReason::Cancelled);
        return;
    }

    if (!req.in_flight_final_chunk) {
        return;
    }

    // Final prompt chunk completed: transition from prefilling_ to decoding_.
    erase_from_phase_list(req.request_id);

    if (req.max_new_tokens == 0) {
        release_running_request(req.request_id, FinishReason::OutputLimit);
        return;
    }

    if (result.first_generated_token.has_value()) {
        const TokenId tok = *result.first_generated_token;
        req.generated_tokens.push_back(tok);
        req.all_tokens.push_back(tok);
        req.last_token = tok;

        if (result.finished) {
            const FinishReason reason = (result.finish_reason != FinishReason::None)
                                            ? result.finish_reason
                                            : FinishReason::StopString;
            release_running_request(req.request_id, reason);
            return;
        }
        if (is_stop_token(req, tok)) {
            release_running_request(req.request_id, FinishReason::StopToken);
            return;
        }
        if (req.generated_tokens.size() >= req.max_new_tokens) {
            release_running_request(req.request_id, FinishReason::OutputLimit);
            return;
        }
    } else {
        req.last_token = req.prompt_tokens.back();
        if (result.finished) {
            const FinishReason reason = (result.finish_reason != FinishReason::None)
                                            ? result.finish_reason
                                            : FinishReason::StopString;
            release_running_request(req.request_id, reason);
            return;
        }
    }

    req.max_spec_width_override = result.next_max_spec_width;
    req.is_decoding = true;
    decoding_.push_back(req.request_id);
}

void Scheduler::finish_prefill_chunk(const PrefillChunkResult& result) {
    if (!step_in_flight_ || in_flight_kind_ != StepPlan::Kind::PrefillChunk) {
        throw std::logic_error("Scheduler::finish_prefill_chunk: no PrefillChunk step in flight");
    }
    if (result.request_id != in_flight_prefill_req_) {
        throw std::logic_error("Scheduler::finish_prefill_chunk: request_id mismatch");
    }

    step_in_flight_ = false;
    in_flight_kind_ = StepPlan::Kind::Idle;
    in_flight_prefill_req_ = 0;

    commit_single_prefill_result(result);
}

void Scheduler::finish_prefill_batch(std::span<const PrefillChunkResult> results) {
    if (!step_in_flight_ || in_flight_kind_ != StepPlan::Kind::PrefillBatch) {
        throw std::logic_error("Scheduler::finish_prefill_batch: no PrefillBatch step in flight");
    }
    if (results.size() != in_flight_prefill_batch_reqs_.size()) {
        throw std::logic_error("Scheduler::finish_prefill_batch: result count mismatch");
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (results[i].request_id != in_flight_prefill_batch_reqs_[i]) {
            throw std::logic_error("Scheduler::finish_prefill_batch: request_id mismatch");
        }
    }

    step_in_flight_ = false;
    in_flight_kind_ = StepPlan::Kind::Idle;
    in_flight_prefill_batch_reqs_.clear();

    for (const auto& res : results) {
        commit_single_prefill_result(res);
    }
}

std::vector<StepPlan::CheckpointOp> Scheduler::finish_decode_step(
    std::span<const DecodeStepResult> results) {
    if (!step_in_flight_ || in_flight_kind_ != StepPlan::Kind::DecodeBatch) {
        throw std::logic_error("Scheduler::finish_decode_step: no DecodeBatch step in flight");
    }

    step_in_flight_ = false;
    in_flight_kind_ = StepPlan::Kind::Idle;
    in_flight_decode_reqs_.clear();

    std::vector<StepPlan::CheckpointOp> gen_end_saves;

    for (const auto& res : results) {
        auto it = running_.find(res.request_id);
        if (it == running_.end()) {
            continue;
        }
        RunningRequest& req = it->second;

        FinishReason finish_reason = FinishReason::None;
        if (res.finished) {
            finish_reason = (res.finish_reason != FinishReason::None) ? res.finish_reason
                                                                      : FinishReason::StopString;
        }
        req.max_spec_width_override = res.next_max_spec_width;

        // Advance KV/GDN processed position by accepted token count and record newly sampled tokens.
        for (TokenId tok : res.accepted_tokens) {
            ++req.pos;
            req.generated_tokens.push_back(tok);
            req.all_tokens.push_back(tok);
            req.last_token = tok;

            if (is_stop_token(req, tok)) {
                if (finish_reason == FinishReason::None) finish_reason = FinishReason::StopToken;
                break;
            }
            if (req.generated_tokens.size() >= req.max_new_tokens) {
                if (finish_reason == FinishReason::None) finish_reason = FinishReason::OutputLimit;
                break;
            }
        }

        if (req.cancelled) {
            release_running_request(res.request_id, FinishReason::Cancelled);
            continue;
        }

        if (finish_reason != FinishReason::None) {
            // Gen-end checkpoint when processed position lands on an aligned 64-token page boundary.
            if (res.allow_gen_end_checkpoint && req.allow_prefix_reuse &&
                req.pos > req.committed_tokens &&
                (req.pos % static_cast<std::uint32_t>(kPageSize)) == 0 &&
                req.pos <= req.all_tokens.size() &&
                (req.pos / static_cast<std::uint32_t>(kPageSize)) <= req.block_table.size()) {
                const std::int32_t ckpt_slot = alloc_ckpt_slot_with_eviction();
                if (ckpt_slot >= 0) {
                    std::int32_t tip_slot = -1;
                    if (commit_segment_to_radix(req, req.pos, ckpt_slot, /*attach_dflash_tip=*/true,
                                                &tip_slot)) {
                        gen_end_saves.push_back(StepPlan::CheckpointOp{
                            StepPlan::CheckpointOp::Save,
                            req.active_slot,
                            ckpt_slot,
                            tip_slot,
                            req.loop.depth,
                        });
                    }
                }
            }
            release_running_request(res.request_id, finish_reason);
        }
    }

    return gen_end_saves;
}

std::vector<CompletedRequestInfo> Scheduler::take_completed() {
    std::vector<CompletedRequestInfo> out;
    out.swap(completed_);
    return out;
}

SchedulerMetrics Scheduler::metrics() const noexcept {
    SchedulerMetrics m = metrics_;
    m.waiting_requests = waiting_.size();
    m.prefilling_requests = prefilling_.size();
    m.decoding_requests = decoding_.size();
    return m;
}

void Scheduler::validate_invariants() const {
    if (prefilling_.size() + decoding_.size() != running_.size()) {
        throw std::logic_error("Scheduler invariant: prefilling + decoding != running");
    }
    if (active_pool_.used_slots() != running_.size()) {
        throw std::logic_error("Scheduler invariant: active_pool.used_slots != running.size");
    }
    for (std::uint64_t id : prefilling_) {
        const auto it = running_.find(id);
        if (it == running_.end() || it->second.is_decoding) {
            throw std::logic_error("Scheduler invariant: corrupt prefilling list");
        }
    }
    for (std::uint64_t id : decoding_) {
        const auto it = running_.find(id);
        if (it == running_.end() || !it->second.is_decoding) {
            throw std::logic_error("Scheduler invariant: corrupt decoding list");
        }
    }
    if (running_.empty() && !radix_.all_locks_released()) {
        throw std::logic_error("Scheduler invariant: leaked Radix locks while idle");
    }
    kv_alloc_.validate_invariants();
    active_pool_.validate_invariants();
    gdn_pool_.validate_invariants();
    dflash_tips_.validate_invariants();
    radix_.validate_invariants();
}

}  // namespace qwengine::cache
