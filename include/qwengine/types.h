// Modified for qwengine from cinference:include/ninfer/types.h @ 383e5db. See NOTICE.
// qwengine changes: text-only single-request API for Qwen4-35B-A3B (direct safetensors loading,
// GPU-resident NVFP4 MoE experts, RAM/mmap FP8 PLE table, MTP + prompt-lookup speculation).

#pragma once

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwengine {

using TokenId = std::int32_t;

// QSA KV cache storage per token per layer: K8V8 (E4M3 K and V, 1032 B, default), K8V4 (E4M3 K,
// 4-bit V, 804 B), BF16 (2048 B).
enum class KvCacheStorage : std::uint8_t {
    K8V8,
    K8V4,
    BF16,
};

[[nodiscard]] constexpr std::string_view kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::K8V8:
        return "k8v8";
    case KvCacheStorage::K8V4:
        return "k8v4";
    case KvCacheStorage::BF16:
        return "bf16";
    }
    return {};
}

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    Lookup,
    Auto,
};

[[nodiscard]] constexpr std::string_view speculative_backend_name(SpeculativeBackend b) noexcept {
    switch (b) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::Lookup:
        return "lookup";
    case SpeculativeBackend::Auto:
        return "auto";
    }
    return {};
}

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::Auto;
    // Upper bounds per source: MTP 1..3 drafts, prompt lookup 1..7 drafts. Zero = source maximum.
    std::uint32_t max_mtp_drafts    = 0;
    std::uint32_t max_lookup_drafts = 0;
};

struct EngineOptions {
    std::filesystem::path model_dir;
    // Optional DFlash2 block-diffusion draft checkpoint directory.
    // When set with backend=Auto or backend=DFlash, DFlash2 replaces MTP.
    std::filesystem::path dflash_dir;
    bool dflash_use_draft_head = true;
    // Optional recurrent-depth middle-block loop adapter directory (e.g. Looped-Qwen4-35B-A3B).
    std::filesystem::path loop_dir;
    std::int32_t loop_depth = 0;  // 0 = adapter default, 1 = off, 2..3 = core loop passes
    std::optional<float> loop_cd_omega;
    std::optional<bool> loop_cd_ref_first;
    // When true with loop_dir, normal (off/low/high) requests run T=1 with 0% loop overhead and
    // only reasoning_effort=xhigh|max (or explicit per-request loop_depth) invokes looping.
    bool loop_xhigh_only = false;
    // Empty selects <model_dir>/tokenizer-compat/chat_template.jinja (or <model_dir>/chat_template.jinja).
    std::filesystem::path chat_template_path;
    int device                         = 0;
    std::uint32_t max_context          = 131072;
    std::uint32_t max_pending_requests = 8;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 4096;
    KvCacheStorage kv_cache            = KvCacheStorage::K8V8;
    SpeculativeOptions speculative;
    bool use_cuda_graph      = true;
    int read_threads         = 8;  // parallel safetensors loader threads
    // Validation mode: BF16 copies of every FP8-row dense matrix.
    bool dense_bf16          = false;
    std::uint32_t snapshots  = 6;
    // Tensor-parallel (TP=2) dual-Spark configuration.
    int tp_size                = 1;  // 1 or 2
    int tp_rank                = 0;  // 0 or 1
    std::string tp_master_addr = "192.168.100.10";
    int tp_master_port         = 29550;
    std::string tp_rail_a      = "rocep1s0f0";
    std::string tp_rail_b      = "roceP2p1s0f0";
    int tp_gid_index           = 3;
    // Continuous batching, paged KV cache, and GDN state checkpointing.
    std::uint32_t max_running_requests = 32;
    std::uint32_t checkpoint_interval  = 1024;
    // 0 = auto-size from free memory leaving >= 18 GiB headroom.
    std::uint32_t kv_cache_pages       = 0;
    // 0 = auto-size.
    std::uint32_t gdn_checkpoint_slots = 0;
    bool enable_vision                 = true;  // load model.visual.* ViT encoder when present
    // When true, maps reasoning_effort "medium" -> "high" for unpatched benchmark scripts;
    // when false, preserves the strict Gateway contract.
    bool compat_medium_effort          = false;
    // Default seed for requests that do not set SamplingOverrides::seed. Unset = random per
    // request (drawn once at submit and reported in ResolvedSamplingParameters).
    std::optional<std::uint64_t> seed;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Qwen4-35B-A3B recommended defaults (matching generation_config.json).
inline constexpr ModelSamplingDefaults kQwen4SamplingDefaults{
    SamplingPreset{1.0F, 20, 0.95F, 0.0F, 0.0F, 0.0F},
    SamplingPreset{0.7F, 20, 0.8F, 0.0F, 1.5F, 0.0F},
};

// std::nullopt means "use the model/mode default"; explicit zero is a real override
// (temperature=0 selects exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<float> repetition_penalty;
    std::optional<std::uint64_t> seed;
};

struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 20;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
    float repetition_penalty = 1.0F;
    bool replay_seed = false;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the thinking phase remains open.
    // Omitted means unlimited. Injected control tokens consume the total output budget but not
    // this model-origin budget.
    std::optional<std::uint32_t> budget;
};

enum class ResponseFormatType : std::uint8_t {
    Text,
    JsonObject,
    JsonSchema,
};

struct ResponseFormat {
    ResponseFormatType type = ResponseFormatType::Text;
    std::string name;
    std::string schema_json;
    bool strict = true;

    [[nodiscard]] bool is_constrained() const noexcept {
        return type != ResponseFormatType::Text;
    }
};

struct LoopExecutionOptions {
    // Unset => server default (adapter depth, or 1 for non-xhigh when loop_xhigh_only is set).
    // Explicit 1 => single-pass non-looped execution; 2..max_passes => recurrent passes.
    std::optional<std::int32_t> depth;
    std::optional<float> cd_omega;
    std::optional<bool> cd_ref_first;
};

struct ResolvedLoopParameters {
    std::int32_t depth = 1;
    float cd_omega     = 0.0F;
    bool cd_ref_first  = true;

    [[nodiscard]] constexpr ResolvedLoopParameters normalized() const noexcept {
        if (depth <= 1) {
            return ResolvedLoopParameters{1, 0.0F, true};
        }
        const float omega = (cd_omega == 0.0F) ? 0.0F : cd_omega;
        const bool ref    = (omega == 0.0F || depth <= 2) ? true : cd_ref_first;
        return ResolvedLoopParameters{depth, omega, ref};
    }

    // 0 for non-looped (depth <= 1) so Radix prefix cache keys stay identical to non-looped builds; unique
    // non-zero bijection for every distinct (depth, cd_omega, cd_ref_first) execution mode.
    [[nodiscard]] std::uint64_t cache_key() const noexcept {
        const ResolvedLoopParameters n = normalized();
        if (n.depth <= 1) return 0ULL;
        const std::uint64_t ref_bit = (!n.cd_ref_first && n.cd_omega != 0.0F && n.depth > 2) ? 1ULL : 0ULL;
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(n.depth)) << 33) |
               (ref_bit << 32) |
               static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(n.cd_omega));
    }

    [[nodiscard]] bool operator==(const ResolvedLoopParameters& other) const noexcept {
        const ResolvedLoopParameters a = normalized();
        const ResolvedLoopParameters b = other.normalized();
        return a.depth == b.depth &&
               std::bit_cast<std::uint32_t>(a.cd_omega) == std::bit_cast<std::uint32_t>(b.cd_omega) &&
               a.cd_ref_first == b.cd_ref_first;
    }
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    ResponseFormat response_format;
    LoopExecutionOptions loop;
};

// Constraints on the next target token. Empty means unconstrained.
struct TokenFilter {
    std::vector<TokenId> ids;
    bool exclude = false;
    bool operator==(const TokenFilter&) const = default;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    bool require_tool_call = false;
    // Bounds only Qwen's emitted function-name grammar.
    std::uint32_t tool_name_max_length = 128;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Model-origin structured output. Protocol adapters own any wire-level call identifier.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

// Terminal interpretation of model-origin tool-call markup. Parameter schemas guide JSON
// normalization but do not validate the call; only a structure/identity failure can return a
// complete marker region to ordinary content.
enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                            = false;
    std::uint32_t structured_call_count         = 0;
    std::uint32_t empty_arguments_omitted       = 0;
    std::uint32_t schema_mismatch_arguments     = 0;
    ToolCallParseFallbackReason fallback_reason = ToolCallParseFallbackReason::None;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

// Wire-independent conversation roles. The frontend lowers Developer to the template's system
// role.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

struct MessagePart {
    enum class Kind : std::uint8_t {
        Text,
        ImageUrl,
    };
    Kind kind = Kind::Text;
    std::string text;       // Kind::Text
    std::string image_url;  // Kind::ImageUrl ("data:image/...;base64,...")
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string content;
    // Optional multimodal content parts. When non-empty, parts take precedence over `content`.
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

// Full OpenAI-style enum. The Qwen4 template accepts xhigh, high (default), low and off;
// None ("none" / "off") disables thinking; other values are rejected by the frontend.
enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "off";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

[[nodiscard]] constexpr std::optional<ReasoningEffort>
parse_reasoning_effort(std::string_view name) noexcept {
    if (name == "none" || name == "off") return ReasoningEffort::None;
    for (auto e : {ReasoningEffort::Minimal, ReasoningEffort::Low, ReasoningEffort::Medium,
                   ReasoningEffort::High, ReasoningEffort::XHigh, ReasoningEffort::Max}) {
        if (reasoning_effort_name(e) == name) {
            return e;
        }
    }
    return std::nullopt;
}

struct PromptOptions {
    // Unset typed fields leave template defaults intact (thinking on, high, preserve on).
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    // JSON object of extra template parameters.
    std::string chat_template_kwargs_json;
    // One JSON object per tool (OpenAI {"type":"function","function":{...}} form).
    std::vector<std::string> tool_jsons;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidRequest,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t image_tokens  = 0;
};

struct PromptPreparationStats {
    double seconds          = 0.0;
    double render_seconds   = 0.0;
    double tokenize_seconds = 0.0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// Published once before any OutputDelta, after the snapshot-reuse choice.
struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested) : requested_(std::move(requested)) {}

    [[nodiscard]] bool requested() const { return requested_ && requested_(); }

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to host-side prompt preparation. Empty values = unbounded.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

struct GenerationTimings {
    double prepare_seconds         = 0.0;
    double first_token_seconds     = 0.0;
    double prefill_seconds         = 0.0;
    double decode_seconds          = 0.0;
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    double total_seconds           = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend     = SpeculativeBackend::None;
    std::uint64_t rounds           = 0;
    std::uint64_t mtp_rounds       = 0;
    std::uint64_t lookup_rounds    = 0;
    std::uint64_t drafted_tokens   = 0;
    std::uint64_t accepted_tokens  = 0;
    std::uint64_t mtp_drafted      = 0;
    std::uint64_t mtp_accepted     = 0;
    std::uint64_t lookup_drafted   = 0;
    std::uint64_t lookup_accepted  = 0;
    std::uint64_t plain_steps      = 0;
    std::vector<std::uint64_t> accepted_per_position;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool applied                        = false;
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    // Prompt tokens restored from a session snapshot / reused KV instead of prefilled.
    std::uint32_t reused_prompt_tokens = 0;
    GenerationTimings timings;
    SpeculativeStats speculative;
    ThinkingBudgetStats thinking;
};

struct MemorySummary {
    int device                       = 0;
    std::uint32_t max_context        = 0;
    KvCacheStorage kv_cache          = KvCacheStorage::K8V8;
    std::size_t device_total_bytes   = 0;
    std::size_t device_free_at_start = 0;
    std::size_t dense_weight_bytes   = 0;
    std::size_t expert_weight_bytes  = 0;
    std::size_t state_bytes          = 0;
    std::size_t workspace_bytes      = 0;
    std::size_t host_embed_bytes     = 0;
    std::size_t ple_table_bytes      = 0;
    std::size_t host_pinned_bytes    = 0;
    std::uint32_t snapshot_slots     = 0;
    std::uint32_t snapshot_occupied  = 0;
};

// Monotonic counters plus derived rates since engine start (consumers diff two snapshots for
// interval values of the counters).
struct RuntimeStats {
    std::uint64_t requests                = 0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t reused_prompt_tokens    = 0;  // snapshot/KV-reused prompt tokens
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_steps            = 0;  // verify/decode graph launches
    double prefill_seconds                = 0.0;
    double decode_seconds                 = 0.0;
    // Speculation: drafted/accepted tokens and rounds per source; accepted per round =
    // accepted / rounds (0 when no rounds).
    std::uint64_t mtp_rounds                 = 0;
    std::uint64_t mtp_drafted_tokens         = 0;
    std::uint64_t mtp_accepted_tokens        = 0;
    std::uint64_t lookup_rounds              = 0;
    std::uint64_t lookup_drafted_tokens      = 0;
    std::uint64_t lookup_accepted_tokens     = 0;
    double accepted_tokens_per_round_mtp     = 0.0;
    double accepted_tokens_per_round_lookup  = 0.0;
    // PLE n-gram table lookups served from host RAM/mmap.
    std::uint64_t ple_lookups       = 0;
    std::uint64_t snapshot_restores = 0;
    std::uint32_t waiting_requests     = 0;
    bool active_request                = false;
    std::uint32_t running_requests     = 0;
    std::uint32_t max_running_requests = 1;
    std::uint64_t used_kv_tokens       = 0;
    std::uint64_t max_kv_tokens        = 0;
    std::uint64_t evicted_tokens_total = 0;
    std::uint64_t used_gdn_slots       = 0;
    std::uint64_t max_gdn_slots        = 0;
    double kv_cache_memory_gb          = 0.0;
    double cache_hit_rate              = 0.0;
    std::uint64_t preemptions_total    = 0;
    std::uint64_t cancelled_requests   = 0;
    std::uint64_t total_prompt_tokens  = 0;
};

// Engine construction failure caused by machine resources (VRAM, pinned/host RAM, files).
// Applications exit with exit_code() (2 by default) after printing what().
class StartupError final : public std::runtime_error {
public:
    explicit StartupError(std::string message, int exit_code = 2)
        : std::runtime_error(std::move(message)), exit_code_(exit_code) {}

    [[nodiscard]] int exit_code() const noexcept { return exit_code_; }

private:
    int exit_code_;
};

struct LoadSummary {
    std::string architecture;
    std::string model_name;
    std::filesystem::path model_dir;
    double load_seconds                = 0.0;
    std::uint64_t bytes_read           = 0;
    std::uint64_t host_to_device_bytes = 0;
};

}  // namespace qwengine
