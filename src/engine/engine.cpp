// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one engine thread constructs and owns the runtime and performs every runtime call.
// submit() enqueues into a FIFO (max_pending_requests waiting, one active); GenerationHandle::wait()
// pumps the request's events (start, progress, timing, deltas) to the caller's OutputSink on the
// caller thread. Cancellation (handle destruction, CancellationView, sink failure) is honoured
// between prefill chunks and decode steps. Prompt rendering/tokenization runs on the caller thread
// (the frontend is immutable).
#include "qwengine/engine.h"

#include "cache/gdn_pool_allocator.h"
#include "cache/kv_allocator.h"
#include "cache/radix_tree.h"
#include "cache/scheduler.h"
#include "comm/rdma_transport.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "kernels/vision/vision_dims.h"
#include "model/batch_step_runner.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats = kMaxLookupDrafts;

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Thrown from the prefill hook to abort a cancelled prompt at a chunk boundary.
struct PrefillCancelled {
    std::int32_t position = 0;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

// QWENGINE_DRAFT_SHAPE="scale/cut[,scale/cut...]" sets the drafter proposal shaping
// per draft slot (entry j -> slot j; the last entry repeats for later slots). Default 0.6/0.9 for
// every slot: +7.8% +- 1.4% DMTP accepted drafts/round at t=1.0 (108 paired requests, fresh seeds);
// "1/1" restores the unshaped proposal. Outputs stay exact (verification uses the shaped q).
void apply_draft_shape(kernels::SamplingConfig& sampling) {
    static const std::vector<std::pair<float, float>> shape = [] {
        std::vector<std::pair<float, float>> out;
        const char* env = std::getenv("QWENGINE_DRAFT_SHAPE");
        std::string spec(env != nullptr ? env : "0.6/0.9");
        std::size_t start = 0;
        while (start <= spec.size() && out.size() < 8) {
            const std::size_t end   = std::min(spec.find(',', start), spec.size());
            const std::string item  = spec.substr(start, end - start);
            const std::size_t slash = item.find('/');
            const float scale       = std::stof(item.substr(0, slash));
            const float cut = slash == std::string::npos ? 1.0f : std::stof(item.substr(slash + 1));
            if (!(scale > 0.0f) || !(cut > 0.0f) || cut > 1.0f) {
                throw std::invalid_argument("QWENGINE_DRAFT_SHAPE: bad entry '" + item + "'");
            }
            out.emplace_back(scale, cut);
            start = end + 1;
        }
        spdlog::info("draft shaping: {} per-slot entries from QWENGINE_DRAFT_SHAPE={}", out.size(), spec);
        return out;
    }();
    if (shape.empty()) return;
    for (std::size_t j = 0; j < 8; ++j) {
        const auto& [scale, cut]       = shape[std::min(j, shape.size() - 1)];
        sampling.draft_temp_scale[j]   = scale;
        sampling.draft_cut[j]          = cut;
    }
}

kernels::SamplingConfig to_sampling_config(const ResolvedSamplingParameters& sp) {
    kernels::SamplingConfig sampling;
    sampling.temperature       = sp.temperature;
    sampling.top_k             = sp.top_k;
    sampling.top_p             = sp.top_p;
    sampling.min_p             = sp.min_p;
    sampling.presence_penalty  = sp.presence_penalty;
    sampling.frequency_penalty = sp.frequency_penalty;
    sampling.seed              = sp.seed;
    apply_draft_shape(sampling);
    return sampling;
}

// Per-page 64-bit vision span hashes for RadixTree prefix-cache disambiguation.
std::vector<std::uint64_t> compute_page_vision_hashes(const text::PreparedText& prompt) {
    if (!prompt.has_vision()) return {};
    const std::size_t pages = (prompt.token_ids.size() + cache::kPageSize - 1) / cache::kPageSize;
    std::vector<std::uint64_t> hashes(pages, 0ULL);
    for (std::size_t p = 0; p < pages; ++p) {
        const std::int32_t page_lo = static_cast<std::int32_t>(p * cache::kPageSize);
        const std::int32_t page_hi = page_lo + cache::kPageSize;
        bool intersects            = false;
        for (const auto& img : prompt.images) {
            if (img.token_offset < page_hi && img.token_offset + img.token_count > page_lo) {
                intersects = true;
                break;
            }
        }
        if (!intersects) continue;
        std::array<std::pair<TokenId, std::uint64_t>, cache::kPageSize> pairs{};
        for (int i = 0; i < cache::kPageSize; ++i) {
            const std::int32_t pos = page_lo + i;
            if (static_cast<std::size_t>(pos) >= prompt.token_ids.size()) break;
            std::uint64_t img_hash = 0ULL;
            for (const auto& img : prompt.images) {
                if (pos >= img.token_offset && pos < img.token_offset + img.token_count) {
                    img_hash = img.image.content_hash;
                    break;
                }
            }
            pairs[static_cast<std::size_t>(i)] = {prompt.token_ids[static_cast<std::size_t>(pos)],
                                                  img_hash};
        }
        hashes[p] = cache::PageKey::make_with_vision_spans(pairs).vision_hash;
    }
    return hashes;
}

// Chunk-scoped multimodal vision sideband broadcast from Rank 0 -> Rank 1 on PrefillChunk.
struct VisionSidebandImage {
    std::int32_t grid_h       = 0;
    std::int32_t grid_w       = 0;
    std::int32_t token_offset = 0;
    std::int32_t token_count  = 0;
    std::vector<std::uint16_t> patches;
};

struct VisionChunkSideband {
    std::int32_t rope_delta = 0;
    std::vector<std::int32_t> mrope_t;  // len = T + 1 (last element = block_start)
    std::vector<std::int32_t> mrope_h;  // len = T + 1
    std::vector<std::int32_t> mrope_w;  // len = T + 1
    std::vector<VisionSidebandImage> images;
};

VisionChunkSideband build_vision_chunk_sideband(const text::PreparedText& prompt,
                                                std::uint32_t start_pos, std::uint32_t T) {
    VisionChunkSideband sb;
    sb.rope_delta = prompt.mrope_delta;
    const std::size_t ld = static_cast<std::size_t>(T) + 1u;
    sb.mrope_t.resize(ld);
    sb.mrope_h.resize(ld);
    sb.mrope_w.resize(ld);

    auto mrope_at = [&](const std::vector<std::int32_t>& arr, std::uint32_t pos) -> std::int32_t {
        if (pos < arr.size()) return arr[pos];
        return static_cast<std::int32_t>(pos) + prompt.mrope_delta;
    };
    for (std::uint32_t i = 0; i < T; ++i) {
        sb.mrope_t[i] = mrope_at(prompt.mrope_t, start_pos + i);
        sb.mrope_h[i] = mrope_at(prompt.mrope_h, start_pos + i);
        sb.mrope_w[i] = mrope_at(prompt.mrope_w, start_pos + i);
    }
    const std::uint32_t blk_start = (start_pos / 4u) * 4u;
    sb.mrope_t[T]                 = mrope_at(prompt.mrope_t, blk_start);
    sb.mrope_h[T]                 = mrope_at(prompt.mrope_h, blk_start);
    sb.mrope_w[T]                 = mrope_at(prompt.mrope_w, blk_start);

    const std::int32_t chunk_lo = static_cast<std::int32_t>(start_pos);
    const std::int32_t chunk_hi = static_cast<std::int32_t>(start_pos + T);
    for (const auto& pi : prompt.images) {
        if (pi.token_offset + pi.token_count > chunk_lo && pi.token_offset < chunk_hi) {
            VisionSidebandImage img;
            img.grid_h       = pi.image.grid_h;
            img.grid_w       = pi.image.grid_w;
            img.token_offset = pi.token_offset;
            img.token_count  = pi.token_count;
            img.patches      = pi.image.patches_bf16;
            sb.images.push_back(std::move(img));
        }
    }
    return sb;
}

std::vector<std::uint8_t> serialize_vision_sideband(const VisionChunkSideband& sb) {
    std::vector<std::uint8_t> buf;
    auto append_raw = [&](const void* src, std::size_t n) {
        const auto* p = static_cast<const std::uint8_t*>(src);
        buf.insert(buf.end(), p, p + n);
    };
    auto append_u32 = [&](std::uint32_t v) { append_raw(&v, sizeof(v)); };
    auto append_i32 = [&](std::int32_t v) { append_raw(&v, sizeof(v)); };

    const std::uint32_t mlen = static_cast<std::uint32_t>(sb.mrope_t.size());
    append_i32(sb.rope_delta);
    append_u32(mlen);
    if (mlen > 0) {
        append_raw(sb.mrope_t.data(), sizeof(std::int32_t) * mlen);
        append_raw(sb.mrope_h.data(), sizeof(std::int32_t) * mlen);
        append_raw(sb.mrope_w.data(), sizeof(std::int32_t) * mlen);
    }
    const std::uint32_t nimg = static_cast<std::uint32_t>(sb.images.size());
    append_u32(nimg);
    for (const auto& img : sb.images) {
        append_i32(img.grid_h);
        append_i32(img.grid_w);
        append_i32(img.token_offset);
        append_i32(img.token_count);
        const std::uint32_t plen = static_cast<std::uint32_t>(img.patches.size());
        append_u32(plen);
        if (plen > 0) {
            append_raw(img.patches.data(), sizeof(std::uint16_t) * plen);
        }
    }
    return buf;
}

VisionChunkSideband deserialize_vision_sideband(std::span<const std::uint8_t> bytes,
                                                std::size_t chunk_tokens) {
    std::size_t off = 0;
    auto read_raw   = [&](void* dst, std::size_t n) {
        if (n > bytes.size() - off) {
            throw std::runtime_error("deserialize_vision_sideband: truncated buffer");
        }
        if (n > 0) std::memcpy(dst, bytes.data() + off, n);
        off += n;
    };
    auto read_u32 = [&] {
        std::uint32_t v = 0;
        read_raw(&v, sizeof(v));
        return v;
    };
    auto read_i32 = [&] {
        std::int32_t v = 0;
        read_raw(&v, sizeof(v));
        return v;
    };

    VisionChunkSideband sb;
    sb.rope_delta            = read_i32();
    const std::uint32_t mlen = read_u32();
    if (mlen != chunk_tokens + 1 || mlen > (bytes.size() - off) / (3 * sizeof(std::int32_t))) {
        throw std::runtime_error("invalid vision position count");
    }
    sb.mrope_t.resize(mlen);
    sb.mrope_h.resize(mlen);
    sb.mrope_w.resize(mlen);
    if (mlen > 0) {
        read_raw(sb.mrope_t.data(), sizeof(std::int32_t) * mlen);
        read_raw(sb.mrope_h.data(), sizeof(std::int32_t) * mlen);
        read_raw(sb.mrope_w.data(), sizeof(std::int32_t) * mlen);
    }
    const std::uint32_t nimg = read_u32();
    if (nimg > chunk_tokens || nimg > (bytes.size() - off) / (5 * sizeof(std::uint32_t))) {
        throw std::runtime_error("invalid vision image count");
    }
    sb.images.reserve(nimg);
    for (std::uint32_t i = 0; i < nimg; ++i) {
        VisionSidebandImage img;
        img.grid_h               = read_i32();
        img.grid_w               = read_i32();
        img.token_offset         = read_i32();
        img.token_count          = read_i32();
        const std::uint32_t plen = read_u32();
        const std::int64_t patches = std::int64_t(img.grid_h) * img.grid_w;
        if (img.grid_h <= 0 || img.grid_w <= 0 || img.grid_h % 2 || img.grid_w % 2 ||
            img.token_offset < 0 || img.token_count <= 0 ||
            patches != std::int64_t(img.token_count) * vision_dims::kVisionMergeUnit ||
            patches != plen / vision_dims::kVisionPatchDim || plen % vision_dims::kVisionPatchDim ||
            plen > (bytes.size() - off) / sizeof(std::uint16_t)) {
            throw std::runtime_error("invalid vision patch dimensions");
        }
        img.patches.resize(plen);
        if (plen > 0) {
            read_raw(img.patches.data(), sizeof(std::uint16_t) * plen);
        }
        sb.images.push_back(std::move(img));
    }
    if (off != bytes.size()) {
        throw std::runtime_error("deserialize_vision_sideband: trailing bytes");
    }
    return sb;
}

constexpr std::size_t kMaxControlFrameBytes = 256ULL << 20;

void send_control_frame(comm::RdmaTransport* comm, std::span<const std::uint8_t> bytes) {
    const std::uint64_t len = static_cast<std::uint64_t>(bytes.size());
    if (len > kMaxControlFrameBytes) throw std::length_error("control frame exceeds size limit");
    if (len == 0) {
        comm->send_control(&len, sizeof(len));
        return;
    }
    constexpr std::size_t kStackMax = 4096u;
    if (bytes.size() <= kStackMax) {
        std::uint8_t buf[sizeof(len) + kStackMax];
        std::memcpy(buf, &len, sizeof(len));
        std::memcpy(buf + sizeof(len), bytes.data(), bytes.size());
        comm->send_control(buf, sizeof(len) + bytes.size());
    } else {
        std::vector<std::uint8_t> buf(sizeof(len) + bytes.size());
        std::memcpy(buf.data(), &len, sizeof(len));
        std::memcpy(buf.data() + sizeof(len), bytes.data(), bytes.size());
        comm->send_control(buf.data(), buf.size());
    }
}

std::vector<std::uint8_t> recv_control_frame(comm::RdmaTransport* comm) {
    std::uint64_t len = 0;
    comm->recv_control(&len, sizeof(len));
    if (len > kMaxControlFrameBytes) throw std::length_error("control frame exceeds size limit");
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(len));
    if (len > 0) {
        comm->recv_control(buf.data(), buf.size());
    }
    return buf;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    bool multi_mode = false;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    std::atomic<std::uint32_t> in_flight_prep{0};
    bool stopping  = false;
    bool active    = false;
    bool available = false;
    std::shared_ptr<RequestState> current;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

private:
    struct BatchedRequestContext {
        std::uint64_t req_id = 0;
        std::shared_ptr<RequestState> rq;
        text::OutputSession session;
        GenerationResult result;
        std::vector<TokenId> generated;
        std::uint32_t effective_max_tokens = 0;
        FinishReason limit_reason          = FinishReason::OutputLimit;
        Clock::time_point t_begin{};
        Clock::time_point t_first{};
        bool started_prefill     = false;
        bool start_event_sent    = false;
        bool first_token_sent    = false;
        bool decision_finished   = false;
        bool timed_out           = false;
        FinishReason final_reason = FinishReason::None;
        double prefill_accum_s   = 0.0;
        double decode_accum_s    = 0.0;
        std::vector<TokenId> control_tokens_full;
        std::size_t control_cursor = 0;
    };

    void run(std::promise<void>* ready);
    void run_single();
    void run_batched_rank0();
    void run_batched_rank1();
    void start_runtime();
    void execute_checkpoint_ops(std::span<const cache::StepPlan::CheckpointOp> ops,
                                const io::NgramHistory* restore_history, cudaStream_t s);
    double execute_step_plan(
        const cache::StepPlan& plan, const VisionChunkSideband* vision_sb,
        std::int32_t* first_token_out, std::vector<model::BatchDecodeOutput>* decode_outputs_out,
        std::vector<std::int32_t>* batch_first_tokens_out = nullptr,
        const std::function<void(std::int32_t)>& on_first_token = {},
        const std::function<void(std::span<const std::int32_t>)>& on_batch_first_tokens = {});
    void publish_batched_stats(const cache::RadixTree& radix, const cache::Scheduler& scheduler);
    void process(RequestState& request);
    void publish_stats();

    std::thread worker_;

    // Engine-thread state.
    std::int32_t eos_token_ = dims::kEosToken;
    std::unique_ptr<model::ModelRuntime> rt_;
    std::unique_ptr<model::StepRunner> runner_;
    std::unique_ptr<model::BatchStepRunner> batch_runner_;
    std::unique_ptr<engine::SpeculationController> controller_;
    std::unique_ptr<engine::SessionStore> sessions_;
    text::PromptLookup lookup_;
    bool batch_lookup_enabled_ = false;
    std::vector<std::vector<TokenId>> slot_tokens_;
    std::vector<text::PromptLookup> slot_lookup_;
    std::vector<std::vector<TokenId>> ckpt_tokens_;
    std::vector<std::int32_t> seq_;
    RuntimeStats local_;

    void reset_slot_lookup(std::int32_t active_slot);
    void append_slot_lookup_tokens(std::int32_t active_slot, std::span<const std::int32_t> tokens);
    void save_slot_lookup_tokens(std::int32_t active_slot, std::int32_t ckpt_slot);
    void restore_slot_lookup_tokens(std::int32_t ckpt_slot, std::int32_t active_slot);
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      multi_mode(options.max_running_requests > 1 || options.tp_size > 1),
      frontend([&] {
          if (options.model_dir.empty()) {
              throw std::invalid_argument("EngineOptions.model_dir is empty");
          }
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.max_context >
              std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                            (kernels::kQsaKvPageTokens - 1))) {
              throw std::invalid_argument("max_context exceeds the page-aligned position range");
          }
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{options.chat_template_path, options.max_context,
                                        options.compat_medium_effort});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        if (current) current->cancelled.store(true);
        if (options.tp_rank > 0 && rt_ && rt_->comm()) rt_->comm()->abort_control();
    }
    cv.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        const std::size_t cap =
            multi_mode ? (static_cast<std::size_t>(options.max_running_requests) +
                          static_cast<std::size_t>(options.max_pending_requests))
                       : static_cast<std::size_t>(options.max_pending_requests);
        if (queue.size() >= cap) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (cudaSetDevice(options.device) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    std::filesystem::path dflash_dir = options.dflash_dir;
    if (dflash_dir.empty() && options.speculative.backend == SpeculativeBackend::DFlash) {
        if (std::filesystem::exists(options.model_dir / "dflash2" / "config.json")) {
            dflash_dir = options.model_dir / "dflash2";
        } else {
            throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool mtp = !dflash && options.tp_size == 1 && !multi_mode &&
                     (options.speculative.backend == SpeculativeBackend::Auto ||
                      options.speculative.backend == SpeculativeBackend::Mtp);
    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.loop_dir              = options.loop_dir;
    ro.loop_depth            = options.loop_depth;
    ro.loop_cd_omega         = options.loop_cd_omega;
    ro.loop_cd_ref_first     = options.loop_cd_ref_first;
    ro.max_context           = static_cast<std::int32_t>(options.max_context);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    switch (options.kv_cache) {
    case KvCacheStorage::K8V8:
        ro.kv = kernels::QsaKvFormat::K8V8;
        break;
    case KvCacheStorage::K8V4:
        ro.kv = kernels::QsaKvFormat::K8V4;
        break;
    case KvCacheStorage::BF16:
        ro.kv = kernels::QsaKvFormat::BF16;
        break;
    }
    ro.dense_bf16     = options.dense_bf16;
    ro.mtp            = mtp;
    ro.read_threads   = options.read_threads;
    ro.tp_size        = options.tp_size;
    ro.tp_rank        = options.tp_rank;
    ro.tp_master_addr = options.tp_master_addr;
    ro.tp_master_port = options.tp_master_port;
    ro.tp_rail_a      = options.tp_rail_a;
    ro.tp_rail_b      = options.tp_rail_b;
    ro.tp_gid_index   = options.tp_gid_index;
    ro.max_running =
        multi_mode ? std::max<std::int32_t>(1, static_cast<std::int32_t>(options.max_running_requests))
                   : 1;
    ro.enable_vision = options.enable_vision;

    if (multi_mode) {
        const bool large_mem = (total >= (64ULL << 30)) || (options.tp_size > 1);
        const std::int32_t min_ctx_pages =
            (ro.max_context + cache::kPageSize - 1) / cache::kPageSize;
        if (options.kv_cache_pages > 0) {
            ro.kv_pages = static_cast<std::int32_t>(options.kv_cache_pages);
        } else if (large_mem) {
            std::int32_t auto_pages = 32768;
            if (options.tp_size > 1) {
                // TP=2 on 2x128 GB Spark: 77,824 K8V8 pages = 4,980,736 tokens (~4.75x 1M context)
                // while preserving ~39-40 GiB MemAvailable per Spark (>= 25 GiB safety floor).
                auto_pages = (options.kv_cache == KvCacheStorage::BF16) ? 32768 : 77824;
            } else {
                auto_pages = (options.kv_cache == KvCacheStorage::BF16) ? 24576 : 32768;
            }
            ro.kv_pages = std::max(auto_pages, min_ctx_pages);
        } else {
            ro.kv_pages = min_ctx_pages;
        }

        if (options.gdn_checkpoint_slots > 0) {
            ro.gdn_ckpt_slots = static_cast<std::int32_t>(options.gdn_checkpoint_slots);
        } else if (options.tp_size > 1) {
            ro.gdn_ckpt_slots = 2048;
        } else if (large_mem) {
            ro.gdn_ckpt_slots = 512;
        } else {
            ro.gdn_ckpt_slots = 64;
        }

        ro.dflash_tip_slots = dflash ? 64 : 0;
    }

    rt_        = std::make_unique<model::ModelRuntime>(ro);
    eos_token_ = rt_->config().eos_token_ids.empty() ? dims::kEosToken
                                                     : rt_->config().eos_token_ids.front();

    std::uint32_t snapshot_slots = options.snapshots;
    if (multi_mode) {
        batch_runner_ = std::make_unique<model::BatchStepRunner>(*rt_, options.use_cuda_graph);
        if (options.use_cuda_graph) {
            const char* wb_env = std::getenv("QWENGINE_WARMUP_BATCH_GRAPHS");
            const bool warmup_batch = (wb_env == nullptr || wb_env[0] == '\0' || std::atoi(wb_env) != 0);
            const char* wt8_env = std::getenv("QWENGINE_WARMUP_T8");
            const bool warmup_t8 = (wt8_env != nullptr && wt8_env[0] != '\0' && std::atoi(wt8_env) != 0);
            std::vector<std::int32_t> hot_b;
            if (warmup_batch) {
                constexpr std::int32_t kHotB[] = {2, 4, 6, 8, 12, 16, 24};
                for (const std::int32_t b : kHotB) {
                    if (b <= ro.max_running) hot_b.push_back(b);
                }
            }
            const auto pairs = batch_runner_->recommended_warmup_pairs(hot_b, warmup_t8);
            batch_runner_->warmup_graph_pairs(pairs);
        }
        snapshot_slots = static_cast<std::uint32_t>(rt_->state().gdn_ckpt_slots());
        const bool backend_allows_lookup =
            (options.speculative.backend == SpeculativeBackend::Auto ||
             options.speculative.backend == SpeculativeBackend::Lookup);
        bool env_lookup = true;
        if (const char* env = std::getenv("QWENGINE_BATCH_LOOKUP"); env && env[0]) {
            env_lookup = (env[0] != '0');
        }
        batch_lookup_enabled_ = backend_allows_lookup && env_lookup;
        if (batch_lookup_enabled_) {
            slot_tokens_.assign(static_cast<std::size_t>(ro.max_running), {});
            slot_lookup_.assign(static_cast<std::size_t>(ro.max_running), text::PromptLookup{});
            ckpt_tokens_.assign(static_cast<std::size_t>(rt_->state().gdn_ckpt_slots()), {});
        }
        spdlog::info("Batch PromptLookup hybrid: {}", batch_lookup_enabled_ ? "on" : "off");
    } else {
        runner_ = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph, mtp,
                                                      /*logit_diagnostics=*/false, dflash);
        runner_->warmup_graphs();
        const int source_cap = dflash ? engine::SpeculationController::kMaxDflashDrafts
                                      : engine::SpeculationController::kMaxMtpDrafts;
        const int max_mtp = options.speculative.max_mtp_drafts == 0
                                ? source_cap
                                : static_cast<int>(std::min<std::uint32_t>(
                                      options.speculative.max_mtp_drafts,
                                      static_cast<std::uint32_t>(source_cap)));
        const int max_look = options.speculative.max_lookup_drafts == 0
                                 ? engine::SpeculationController::kMaxLookupDrafts
                                 : static_cast<int>(std::min<std::uint32_t>(
                                       options.speculative.max_lookup_drafts,
                                       engine::SpeculationController::kMaxLookupDrafts));
        controller_ = std::make_unique<engine::SpeculationController>(
            to_mode(options.speculative.backend), max_mtp, max_look);
        int integrated = 0;
        if (snapshot_slots == EngineOptions{}.snapshots &&
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, options.device) ==
                cudaSuccess &&
            integrated != 0 && total >= (64ull << 30)) {
            // Unified-memory GPUs with ample RAM (e.g. DGX Spark 128 GB): keep more lazy prefix
            // snapshots for multi-turn agentic / tool-calling reuse.
            snapshot_slots = 32;
        }
        sessions_ = std::make_unique<engine::SessionStore>(snapshot_slots);
    }

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.model_dir;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = options.device;
    memory.max_context          = options.max_context;
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() +
        rt_->loop_weights().vram_bytes() + rt_->ple_vram_bytes() + rt_->vision_vram_bytes();
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
    memory.state_bytes          = rt_->state().bytes();
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    memory.snapshot_slots       = snapshot_slots;

    local_.max_running_requests = static_cast<std::uint32_t>(rt_->state().max_running());
    local_.max_kv_tokens =
        static_cast<std::uint64_t>(rt_->state().kv_pages()) * static_cast<std::uint64_t>(cache::kPageSize);
    local_.max_gdn_slots      = static_cast<std::uint64_t>(rt_->state().gdn_ckpt_slots());
    local_.kv_cache_memory_gb = static_cast<double>(rt_->state().bytes()) / double(1ULL << 30);
    stats                     = local_;
    available                 = true;
}

void Engine::Impl::reset_slot_lookup(std::int32_t active_slot) {
    if (!batch_lookup_enabled_ || active_slot < 0 ||
        static_cast<std::size_t>(active_slot) >= slot_tokens_.size()) {
        return;
    }
    slot_tokens_[static_cast<std::size_t>(active_slot)].clear();
    slot_lookup_[static_cast<std::size_t>(active_slot)] = text::PromptLookup{};
}

void Engine::Impl::append_slot_lookup_tokens(std::int32_t active_slot,
                                             std::span<const std::int32_t> tokens) {
    if (!batch_lookup_enabled_ || tokens.empty() || active_slot < 0 ||
        static_cast<std::size_t>(active_slot) >= slot_tokens_.size()) {
        return;
    }
    auto& buf = slot_tokens_[static_cast<std::size_t>(active_slot)];
    buf.reserve(buf.size() + tokens.size());
    for (const std::int32_t t : tokens) {
        buf.push_back(static_cast<TokenId>(t));
    }
    constexpr std::size_t kMaxActiveLookupTokens = 32768;
    constexpr std::size_t kKeepLookupTokens      = 16384;
    if (buf.size() > kMaxActiveLookupTokens) {
        buf.erase(buf.begin(), buf.end() - static_cast<std::ptrdiff_t>(kKeepLookupTokens));
    }
}

void Engine::Impl::save_slot_lookup_tokens(std::int32_t active_slot, std::int32_t ckpt_slot) {
    if (!batch_lookup_enabled_ || active_slot < 0 || ckpt_slot < 0 ||
        static_cast<std::size_t>(active_slot) >= slot_tokens_.size() ||
        static_cast<std::size_t>(ckpt_slot) >= ckpt_tokens_.size()) {
        return;
    }
    const auto& src = slot_tokens_[static_cast<std::size_t>(active_slot)];
    auto& dst       = ckpt_tokens_[static_cast<std::size_t>(ckpt_slot)];
    constexpr std::size_t kMaxCkptLookupTokens = 8192;
    if (src.size() <= kMaxCkptLookupTokens) {
        dst = src;
    } else {
        dst.assign(src.end() - static_cast<std::ptrdiff_t>(kMaxCkptLookupTokens), src.end());
    }
}

void Engine::Impl::restore_slot_lookup_tokens(std::int32_t ckpt_slot, std::int32_t active_slot) {
    if (!batch_lookup_enabled_ || active_slot < 0 || ckpt_slot < 0 ||
        static_cast<std::size_t>(active_slot) >= slot_tokens_.size() ||
        static_cast<std::size_t>(ckpt_slot) >= ckpt_tokens_.size()) {
        return;
    }
    slot_tokens_[static_cast<std::size_t>(active_slot)] =
        ckpt_tokens_[static_cast<std::size_t>(ckpt_slot)];
    slot_lookup_[static_cast<std::size_t>(active_slot)] = text::PromptLookup{};
}

void Engine::Impl::execute_checkpoint_ops(std::span<const cache::StepPlan::CheckpointOp> ops,
                                          const io::NgramHistory* restore_history,
                                          cudaStream_t s) {
    if (!ops.empty() && batch_runner_) {
        batch_runner_->finish_pending_tail();
    }
    for (const auto& op : ops) {
        if (op.type == cache::StepPlan::CheckpointOp::Restore) {
            rt_->state().restore_checkpoint(op.ckpt_slot, op.active_slot, s);
            if (op.dflash_tip_slot >= 0 && rt_->state().dflash_tip_slots() > 0) {
                rt_->state().restore_dflash_tip(op.dflash_tip_slot, op.active_slot, s);
            } else if (rt_->state().has_dflash()) {
                // Prevent cross-session DFlash2 SWA KV leakage when restoring an interior node.
                const std::size_t df_bytes =
                    std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim *
                    sizeof(__nv_bfloat16);
                for (std::int32_t l = 0; l < kernels::kDflashLayers; ++l) {
                    CUDA_CHECK(
                        cudaMemsetAsync(rt_->state().dflash_k_ring(l, op.active_slot), 0, df_bytes, s));
                    CUDA_CHECK(
                        cudaMemsetAsync(rt_->state().dflash_v_ring(l, op.active_slot), 0, df_bytes, s));
                }
            }
            const io::NgramHistory hist =
                restore_history != nullptr ? *restore_history : io::NgramHistory::start(eos_token_);
            batch_runner_->reset_slot(op.active_slot, hist, s);
            batch_runner_->restore_slot_supplement(op.ckpt_slot, op.active_slot);
            restore_slot_lookup_tokens(op.ckpt_slot, op.active_slot);
        } else {
            rt_->state().save_checkpoint(op.active_slot, op.ckpt_slot, s);
            if (op.dflash_tip_slot >= 0 && rt_->state().dflash_tip_slots() > 0) {
                rt_->state().save_dflash_tip(op.active_slot, op.dflash_tip_slot, s);
            }
            batch_runner_->save_slot_supplement(op.active_slot, op.ckpt_slot);
            save_slot_lookup_tokens(op.active_slot, op.ckpt_slot);
        }
    }
}

double Engine::Impl::execute_step_plan(
    const cache::StepPlan& plan, const VisionChunkSideband* vision_sb,
    std::int32_t* first_token_out, std::vector<model::BatchDecodeOutput>* decode_outputs_out,
    std::vector<std::int32_t>* batch_first_tokens_out,
    const std::function<void(std::int32_t)>& on_first_token,
    const std::function<void(std::span<const std::int32_t>)>& on_batch_first_tokens) {
    cudaStream_t s = rt_->stream();
    const auto t0  = Clock::now();

    if (plan.kind == cache::StepPlan::Kind::PrefillChunk) {
        batch_runner_->finish_pending_tail();
        const auto& pf = plan.prefill;
        const io::NgramHistory hist{pf.history_prev1, pf.history_prev2};
        execute_checkpoint_ops(plan.pre_ops, &hist, s);
        const bool cold_start = pf.reset_active_slot && (pf.start_pos == 0u);
        if (pf.reset_active_slot) {
            if (cold_start) {
                const bool df_covers_chunk =
                    pf.is_final_chunk &&
                    (static_cast<std::int32_t>(pf.tokens.size()) <= rt_->ws().dflash_max_ctx_rows);
                rt_->state().clear_active_slot(pf.active_slot, s, /*skip_gdn=*/true,
                                               /*skip_dflash=*/df_covers_chunk, /*skip_ple=*/false);
            } else {
                rt_->state().clear_active_slot(pf.active_slot, s);
            }
            batch_runner_->reset_slot(pf.active_slot, io::NgramHistory::start(eos_token_), s);
            reset_slot_lookup(pf.active_slot);
        }
        if (!pf.block_table_delta.empty()) {
            rt_->state().upload_block_table(pf.active_slot, pf.block_table_delta,
                                            static_cast<std::int32_t>(pf.block_table_offset), s);
        }

        model::EncodedVisionBatch encoded_vision;
        std::vector<std::int32_t> vision_chunk_pos;
        model::VisionChunkInput vci{};
        const model::VisionChunkInput* vci_ptr = nullptr;
        if (vision_sb != nullptr) {
            const std::int32_t T  = static_cast<std::int32_t>(pf.tokens.size());
            const std::int32_t p0 = static_cast<std::int32_t>(pf.start_pos);
            vci.mrope_t           = vision_sb->mrope_t.data();
            vci.mrope_h           = vision_sb->mrope_h.data();
            vci.mrope_w           = vision_sb->mrope_w.data();
            vci.mrope_len         = static_cast<std::int32_t>(vision_sb->mrope_t.size());
            vci.full_prompt_mrope = false;
            vci.rope_delta        = vision_sb->rope_delta;

            if (!vision_sb->images.empty()) {
                std::vector<model::VisionImageInput> imgs;
                imgs.reserve(vision_sb->images.size());
                for (const auto& img : vision_sb->images) {
                    model::VisionImageInput vii;
                    vii.grid_h       = img.grid_h;
                    vii.grid_w       = img.grid_w;
                    vii.patches      = img.patches.data();
                    vii.token_offset = img.token_offset;
                    vii.token_count  = img.token_count;
                    imgs.push_back(vii);
                }
                encoded_vision = rt_->encode_vision(imgs, p0);
                if (encoded_vision.embeds != nullptr && !encoded_vision.token_positions.empty()) {
                    const auto* vpos = encoded_vision.token_positions.data();
                    const auto vn    = static_cast<std::int32_t>(encoded_vision.token_positions.size());
                    const auto* lo   = std::lower_bound(vpos, vpos + vn, p0);
                    const auto* hi   = std::lower_bound(lo, vpos + vn, p0 + T);
                    const auto cnt   = static_cast<std::int32_t>(hi - lo);
                    if (cnt > 0) {
                        const auto first_idx = static_cast<std::size_t>(lo - vpos);
                        vision_chunk_pos.resize(static_cast<std::size_t>(cnt));
                        for (std::int32_t i = 0; i < cnt; ++i) {
                            vision_chunk_pos[static_cast<std::size_t>(i)] = lo[i] - p0;
                        }
                        vci.vision_embeds    = encoded_vision.embeds + first_idx * dims::kHidden;
                        vci.vision_chunk_pos = vision_chunk_pos.data();
                        vci.vision_count     = cnt;
                    }
                }
            }
            vci_ptr = &vci;
        }

        kernels::SamplingConfig sc = to_sampling_config(pf.sampling);
        sc.token_counts = batch_runner_->restore_penalties(pf.active_slot, pf.penalty_history, s);
        std::int32_t sampled_first       = 0;
        std::function<void(std::int32_t)> on_chunk_first;
        if (pf.is_final_chunk && on_first_token) {
            on_chunk_first = [&](std::int32_t tok) {
                if (pf.forced_token >= 0) tok = pf.forced_token;
                on_first_token(tok);
            };
        }
        rt_->prefill_paged_chunk(
            pf.active_slot, pf.tokens, static_cast<std::int32_t>(pf.start_pos), {}, hist,
            &batch_runner_->slot_history(pf.active_slot), pf.is_final_chunk, &sc, sc.seed,
            pf.is_final_chunk ? &sampled_first : nullptr, vci_ptr, cold_start, on_chunk_first,
            /*sync_after_dflash=*/!pf.is_final_chunk);

        batch_runner_->note_slot_tokens(pf.active_slot, pf.tokens);
        append_slot_lookup_tokens(pf.active_slot, pf.tokens);
        execute_checkpoint_ops(plan.post_ops, nullptr, s);
        if (pf.is_final_chunk) {
            if (pf.forced_token >= 0) sampled_first = pf.forced_token;
            const std::int32_t first_arr[1] = {sampled_first};
            batch_runner_->note_slot_tokens(pf.active_slot, first_arr);
            append_slot_lookup_tokens(pf.active_slot, first_arr);
            batch_runner_->draft_after_prefill(
                pf.active_slot, sampled_first,
                static_cast<std::int32_t>(pf.start_pos + pf.tokens.size()), sc, s);
            if (!rt_->has_dflash()) {
                CUDA_CHECK(cudaStreamSynchronize(s));
            }
            if (first_token_out != nullptr) *first_token_out = sampled_first;
        } else if (!plan.post_ops.empty()) {
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
    } else if (plan.kind == cache::StepPlan::Kind::PrefillBatch) {
        batch_runner_->finish_pending_tail();
        for (const auto& op : plan.pre_ops) {
            io::NgramHistory hist = io::NgramHistory::start(eos_token_);
            for (const auto& pf : plan.prefill_batch) {
                if (pf.active_slot == op.active_slot) {
                    hist = io::NgramHistory{pf.history_prev1, pf.history_prev2};
                    break;
                }
            }
            const std::array<cache::StepPlan::CheckpointOp, 1> single_op{op};
            execute_checkpoint_ops(single_op, &hist, s);
        }

        std::int32_t total_batch_tokens = 0;
        for (const auto& pf : plan.prefill_batch) {
            total_batch_tokens += static_cast<std::int32_t>(pf.tokens.size());
        }
        const bool df_covers_batch = (total_batch_tokens <= rt_->ws().dflash_max_ctx_rows);

        std::vector<model::PackedPrefillRequest> preqs;
        preqs.reserve(plan.prefill_batch.size());
        for (const auto& pf : plan.prefill_batch) {
            const bool cold_start = pf.reset_active_slot && (pf.start_pos == 0u) && pf.is_final_chunk;
            if (pf.reset_active_slot) {
                if (!cold_start) {
                    rt_->state().clear_active_slot(pf.active_slot, s);
                } else if (!df_covers_batch) {
                    rt_->state().clear_active_slot(pf.active_slot, s, /*skip_gdn=*/true,
                                                   /*skip_dflash=*/false, /*skip_ple=*/true);
                }
                batch_runner_->reset_slot(pf.active_slot, io::NgramHistory::start(eos_token_), s);
            reset_slot_lookup(pf.active_slot);
            }
            if (!pf.block_table_delta.empty()) {
                rt_->state().upload_block_table(pf.active_slot, pf.block_table_delta,
                                                static_cast<std::int32_t>(pf.block_table_offset),
                                                s);
            }
            model::PackedPrefillRequest pr;
            pr.active_slot   = pf.active_slot;
            pr.tokens        = pf.tokens;
            pr.start_pos     = static_cast<std::int32_t>(pf.start_pos);
            pr.history       = io::NgramHistory{pf.history_prev1, pf.history_prev2};
            pr.history_out   = &batch_runner_->slot_history(pf.active_slot);
            pr.sampling      = to_sampling_config(pf.sampling);
            pr.sampling.token_counts = batch_runner_->restore_penalties(pf.active_slot, pf.penalty_history, s);
            pr.seed          = pr.sampling.seed;
            pr.enable_dflash = pf.enable_dflash;
            pr.cold_start    = cold_start;
            preqs.push_back(pr);
        }

        std::vector<std::int32_t> sampled_first(plan.prefill_batch.size(), 0);
        std::function<void(std::span<const std::int32_t>)> on_packed_first;
        if (on_batch_first_tokens) {
            on_packed_first = [&](std::span<const std::int32_t> toks) {
                bool any_forced = false;
                for (const auto& pf : plan.prefill_batch) {
                    if (pf.is_final_chunk && pf.forced_token >= 0) {
                        any_forced = true;
                        break;
                    }
                }
                if (!any_forced) {
                    on_batch_first_tokens(toks);
                    return;
                }
                std::vector<std::int32_t> adjusted(toks.begin(), toks.end());
                for (std::size_t i = 0; i < plan.prefill_batch.size() && i < adjusted.size(); ++i) {
                    if (plan.prefill_batch[i].is_final_chunk &&
                        plan.prefill_batch[i].forced_token >= 0) {
                        adjusted[i] = plan.prefill_batch[i].forced_token;
                    }
                }
                on_batch_first_tokens(adjusted);
            };
        }
        rt_->prefill_packed_batch(preqs, sampled_first, on_packed_first,
                                  /*sync_after_dflash=*/false);
        for (const auto& pf : plan.prefill_batch) {
            batch_runner_->note_slot_tokens(pf.active_slot, pf.tokens);
            append_slot_lookup_tokens(pf.active_slot, pf.tokens);
        }
        execute_checkpoint_ops(plan.post_ops, nullptr, s);

        std::vector<model::BatchStepRunner::PrefillDraftItem> draft_items;
        draft_items.reserve(plan.prefill_batch.size());
        bool any_dflash_draft = false;
        for (std::size_t i = 0; i < plan.prefill_batch.size(); ++i) {
            const auto& pf = plan.prefill_batch[i];
            if (!pf.is_final_chunk) continue;
            if (pf.forced_token >= 0) sampled_first[i] = pf.forced_token;
            const std::int32_t first_arr[1] = {sampled_first[i]};
            batch_runner_->note_slot_tokens(pf.active_slot, first_arr);
            append_slot_lookup_tokens(pf.active_slot, first_arr);
            model::BatchStepRunner::PrefillDraftItem item;
            item.active_slot   = pf.active_slot;
            item.first_token   = sampled_first[i];
            item.prompt_len    = static_cast<std::int32_t>(pf.start_pos + pf.tokens.size());
            item.enable_dflash = pf.enable_dflash;
            item.sampling      = to_sampling_config(pf.sampling);
            if (item.enable_dflash && rt_->has_dflash()) any_dflash_draft = true;
            draft_items.push_back(item);
        }
        if (!draft_items.empty()) {
            batch_runner_->draft_after_prefill_batch(draft_items, s);
        }
        if (!any_dflash_draft) {
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
        if (batch_first_tokens_out != nullptr) {
            *batch_first_tokens_out = std::move(sampled_first);
        }
    } else if (plan.kind == cache::StepPlan::Kind::DecodeBatch) {
        execute_checkpoint_ops(plan.pre_ops, nullptr, s);
        std::vector<model::BatchDecodeEntry> entries;
        entries.reserve(plan.decode_entries.size());
        std::vector<std::uint8_t> lookup_proposed(plan.decode_entries.size(), 0u);
        for (std::size_t i = 0; i < plan.decode_entries.size(); ++i) {
            const auto& e = plan.decode_entries[i];
            if (!e.kv_pages_delta.empty()) {
                rt_->state().upload_block_table(e.active_slot, e.kv_pages_delta,
                                                static_cast<std::int32_t>(e.block_table_offset), s);
            }
            model::BatchDecodeEntry bde;
            bde.active_slot   = e.active_slot;
            bde.position      = static_cast<std::int32_t>(e.pos);
            bde.anchor        = e.last_token;
            bde.forced_token  = e.forced_token;
            bde.spec_width    = e.spec_width;
            bde.enable_dflash = e.enable_dflash;
            bde.sampling      = to_sampling_config(e.sampling);
            bde.seq_step      = e.seq_step;
            bde.rope_delta    = e.rope_delta;

            if (batch_lookup_enabled_ && e.forced_token < 0 && e.spec_width > 1 &&
                e.active_slot >= 0 &&
                static_cast<std::size_t>(e.active_slot) < slot_tokens_.size()) {
                auto& ctx_toks = slot_tokens_[static_cast<std::size_t>(e.active_slot)];
                if (!ctx_toks.empty() && ctx_toks.back() != static_cast<TokenId>(e.last_token)) {
                    // Resync deterministically on both ranks after control-token truncation.
                    const std::size_t scan =
                        std::min<std::size_t>(ctx_toks.size(), model::kStepMaxTokens);
                    for (std::size_t back = 1; back < scan; ++back) {
                        if (ctx_toks[ctx_toks.size() - 1 - back] ==
                            static_cast<TokenId>(e.last_token)) {
                            ctx_toks.resize(ctx_toks.size() - back);
                            break;
                        }
                    }
                }
                if (!ctx_toks.empty() && ctx_toks.back() == static_cast<TokenId>(e.last_token)) {
                    const std::size_t want = static_cast<std::size_t>(
                        std::min<std::int32_t>(e.spec_width - 1, kernels::kDflashDraftSlots));
                    std::array<TokenId, kernels::kDflashDraftSlots> prop{};
                    auto& lk           = slot_lookup_[static_cast<std::size_t>(e.active_slot)];
                    const std::uint32_t got =
                        lk.propose(ctx_toks, std::span<TokenId>(prop.data(), want));
                    if (got > 0u) {
                        for (std::uint32_t j = 0; j < got; ++j) {
                            bde.lookup_drafts[j] = static_cast<std::int32_t>(prop[j]);
                        }
                        bde.lookup_count     = static_cast<std::int32_t>(got);
                        bde.lookup_prob      = std::exp(lk.log_probability());
                        bde.lookup_confident = lk.confident();
                        lookup_proposed[i]   = 1u;
                    }
                }
            }
            entries.push_back(bde);
        }
        auto outputs = batch_runner_->step(entries, /*defer_tail=*/plan.post_ops.empty());
        if (batch_lookup_enabled_) {
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                const std::int32_t slot = entries[i].active_slot;
                if (slot < 0 || static_cast<std::size_t>(slot) >= slot_tokens_.size()) continue;
                const auto toks = outputs[i].tokens();
                if (lookup_proposed[i] != 0u) {
                    std::array<TokenId, model::kStepMaxTokens> committed{};
                    for (std::size_t j = 0; j < toks.size(); ++j) {
                        committed[j] = static_cast<TokenId>(toks[j]);
                    }
                    slot_lookup_[static_cast<std::size_t>(slot)].observe(
                        std::span<const TokenId>(committed.data(), toks.size()));
                }
                append_slot_lookup_tokens(slot, toks);
            }
        }
        execute_checkpoint_ops(plan.post_ops, nullptr, s);
        if (!plan.post_ops.empty()) {
            CUDA_CHECK(cudaStreamSynchronize(s));
        }
        if (decode_outputs_out != nullptr) {
            *decode_outputs_out = std::move(outputs);
        }
    }

    return seconds_between(t0, Clock::now());
}

void Engine::Impl::publish_batched_stats(const cache::RadixTree& radix,
                                         const cache::Scheduler& scheduler) {
    const cache::RadixMetrics rm     = radix.metrics();
    const cache::SchedulerMetrics sm = scheduler.metrics();

    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;

    local_.waiting_requests = static_cast<std::uint32_t>(sm.waiting_requests);
    local_.running_requests =
        static_cast<std::uint32_t>(sm.prefilling_requests + sm.decoding_requests);
    local_.active_request       = (local_.running_requests > 0);
    local_.max_running_requests = static_cast<std::uint32_t>(rt_->state().max_running());
    local_.used_kv_tokens =
        static_cast<std::uint64_t>(rm.used_kv_pages) * static_cast<std::uint64_t>(cache::kPageSize);
    local_.max_kv_tokens = static_cast<std::uint64_t>(rm.capacity_kv_pages) *
                           static_cast<std::uint64_t>(cache::kPageSize);
    local_.evicted_tokens_total = rm.evicted_tokens_total;
    local_.used_gdn_slots       = static_cast<std::uint64_t>(rm.used_gdn_slots);
    local_.max_gdn_slots        = static_cast<std::uint64_t>(rm.capacity_gdn_slots);
    local_.kv_cache_memory_gb   = static_cast<double>(rt_->state().bytes()) / double(1ULL << 30);
    local_.cache_hit_rate       = rm.cache_hit_rate();
    local_.preemptions_total    = sm.preemptions_total;
    local_.cancelled_requests   = sm.cancelled_requests;
    local_.total_prompt_tokens  = rm.prompt_tokens_total;

    std::lock_guard lock(mu);
    stats                    = local_;
    active                   = local_.active_request;
    memory.snapshot_occupied = static_cast<std::uint32_t>(rm.used_gdn_slots);
    memory.host_pinned_bytes = rt_->host_pinned_bytes();
}

void Engine::Impl::run_batched_rank0() {
    cache::KvBlockAllocator kv_alloc(static_cast<std::size_t>(rt_->state().kv_pages()));
    cache::ActiveSlotPool active_pool(static_cast<std::size_t>(rt_->state().max_running()));
    cache::GdnCheckpointPool gdn_pool(static_cast<std::size_t>(rt_->state().gdn_ckpt_slots()));
    cache::DFlashTipCache dflash_tips(static_cast<std::size_t>(rt_->state().dflash_tip_slots()));

    const std::uint32_t ckpt_interval =
        std::max<std::uint32_t>(cache::kPageSize, (options.checkpoint_interval / cache::kPageSize) *
                                                      cache::kPageSize);
    const std::uint32_t max_rt_chunk =
        static_cast<std::uint32_t>(std::max<std::int32_t>(cache::kPageSize, rt_->options().prefill_chunk));
    const std::uint32_t chunk_size = std::max<std::uint32_t>(
        cache::kPageSize,
        (std::min<std::uint32_t>(options.prefill_chunk, max_rt_chunk) / cache::kPageSize) *
            cache::kPageSize);

    cache::RadixTree radix_tree(kv_alloc, gdn_pool,
                                rt_->state().dflash_tip_slots() > 0 ? &dflash_tips : nullptr,
                                ckpt_interval);

    const bool enable_spec =
        (rt_->has_dflash() || batch_lookup_enabled_) &&
        options.speculative.backend != SpeculativeBackend::None;
    cache::SchedulerConfig sched_cfg;
    sched_cfg.max_running             = rt_->state().max_running();
    sched_cfg.max_pending             = std::max<int>(1, static_cast<int>(options.max_pending_requests));
    sched_cfg.prefill_chunk_size      = static_cast<int>(chunk_size);
    sched_cfg.checkpoint_interval     = static_cast<int>(ckpt_interval);
    sched_cfg.decode_priority_ratio   = 2;
    sched_cfg.short_prefill_threshold = 256;
    sched_cfg.reserve_pages_per_running = 4;
    sched_cfg.default_spec_width      = enable_spec ? 8 : 1;
    sched_cfg.high_batch_spec_width   = enable_spec ? 4 : 1;
    sched_cfg.high_batch_threshold    = 12;
    sched_cfg.max_context             = static_cast<std::uint32_t>(rt_->options().max_context);

    cache::Scheduler scheduler(sched_cfg, kv_alloc, active_pool, gdn_pool, dflash_tips, radix_tree);
    std::unordered_map<std::uint64_t, BatchedRequestContext> active_requests;

    const std::int32_t capacity     = rt_->options().max_context;
    comm::RdmaTransport* const comm = (rt_->tp_size() > 1) ? rt_->comm() : nullptr;

    auto publish_ctx_output = [](BatchedRequestContext& ctx, text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? ctx.result.reasoning : ctx.result.content) +=
                delta.text;
            if (ctx.rq->streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                ctx.rq->push(std::move(e));
            }
        }
    };

    auto push_ctx_timing = [](BatchedRequestContext& ctx) {
        if (!ctx.rq->streaming() || !ctx.rq->observation.live_timings || !ctx.first_token_sent) {
            return;
        }
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(ctx.generated.size()),
                                               ns_between(ctx.t_begin, ctx.t_first),
                                               ns_between(ctx.t_first, Clock::now())};
        ctx.rq->push(std::move(e));
    };

    auto push_ctx_progress = [](BatchedRequestContext& ctx, std::uint32_t position) {
        if (!ctx.rq->streaming() || !ctx.rq->observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{ctx.rq->summary.prompt_tokens,
                                    ctx.result.reused_prompt_tokens,
                                    position,
                                    ns_between(ctx.t_begin, Clock::now())};
        ctx.rq->push(std::move(e));
    };

    auto compute_next_spec_cap = [&](const BatchedRequestContext& ctx,
                                     std::uint32_t pos_after) -> int {
        if (!ctx.control_tokens_full.empty()) return 1;
        const std::uint32_t rem =
            ctx.effective_max_tokens > ctx.generated.size()
                ? static_cast<std::uint32_t>(ctx.effective_max_tokens - ctx.generated.size())
                : 0u;
        const std::uint32_t model_rem = ctx.session.model_token_budget_remaining(rem);
        int cap                       = (model_rem < 8u) ? std::max<int>(1, static_cast<int>(model_rem)) : 0;
        if (pos_after + 4u > static_cast<std::uint32_t>(capacity)) {
            cap = 1;
        } else if (pos_after + 8u > static_cast<std::uint32_t>(capacity)) {
            cap = (cap == 0) ? 4 : std::min(cap, 4);
        }
        return cap;
    };

    auto consume_control = [&](BatchedRequestContext& ctx, std::uint32_t pos_after, auto& result) {
        ++ctx.control_cursor;
        if (ctx.control_cursor >= ctx.control_tokens_full.size()) {
            const std::uint32_t rem =
                ctx.effective_max_tokens > ctx.generated.size()
                    ? static_cast<std::uint32_t>(ctx.effective_max_tokens -
                                                 ctx.generated.size())
                    : 0u;
            const text::OutputDecision dec =
                ctx.session.preview_control(ctx.control_tokens_full, rem);
            publish_ctx_output(ctx, ctx.session.commit_preview());
            ctx.generated.insert(ctx.generated.end(),
                                 ctx.control_tokens_full.begin(),
                                 ctx.control_tokens_full.end());
            push_ctx_timing(ctx);
            ctx.control_tokens_full.clear();
            ctx.control_cursor = 0;

            result.finished      = dec.finished();
            result.finish_reason = dec.finish_reason;
            if (dec.finished()) {
                ctx.decision_finished = true;
                ctx.final_reason      = dec.finish_reason;
            } else if (pos_after + 1u > static_cast<std::uint32_t>(capacity)) {
                const auto term =
                    ctx.session.preview_terminal(FinishReason::ContextCapacity);
                publish_ctx_output(ctx, ctx.session.commit_preview());
                result.finished          = true;
                result.finish_reason     = term.finish_reason;
                ctx.decision_finished = true;
                ctx.final_reason      = term.finish_reason;
            } else {
                result.next_max_spec_width = compute_next_spec_cap(ctx, pos_after);
            }
        } else {
            result.next_max_spec_width = 1;
        }
    };

    auto consume_first_token = [&](BatchedRequestContext& ctx, TokenId first_token,
                                   std::uint32_t end_pos, Clock::time_point sampled_at,
                                   cache::PrefillChunkResult& pcr) {
        if (!ctx.first_token_sent) {
            ctx.t_first                            = sampled_at;
            ctx.first_token_sent                   = true;
            ctx.result.timings.prefill_seconds     = ctx.prefill_accum_s;
            ctx.result.timings.prompt_wall_seconds = seconds_between(ctx.t_begin, ctx.t_first);
            ctx.result.timings.first_token_seconds =
                ctx.rq->preparation.seconds + seconds_between(ctx.rq->submitted, ctx.t_first);
        }

        if (!ctx.control_tokens_full.empty()) {
            pcr.first_generated_token = first_token;
            consume_control(ctx, end_pos, pcr);
        } else {
            const std::uint32_t remaining =
                ctx.effective_max_tokens > ctx.generated.size()
                    ? static_cast<std::uint32_t>(ctx.effective_max_tokens - ctx.generated.size())
                    : 0u;
            const TokenId tok_arr[1] = {first_token};
            const text::OutputDecision dec =
                ctx.session.preview_model(tok_arr, remaining, ctx.limit_reason);
            publish_ctx_output(ctx, ctx.session.commit_preview());
            if (dec.accepted_tokens > 0) {
                ctx.generated.push_back(first_token);
            }
            push_ctx_timing(ctx);

            if (dec.continuation == text::ContinuationAction::ApplyTargetControl) {
                const auto ctrl = ctx.session.pending_control_tokens();
                ctx.control_tokens_full.assign(ctrl.begin(), ctrl.end());
                ctx.control_cursor = 0;
            }
            pcr.first_generated_token = first_token;
            pcr.finished              = dec.finished();
            pcr.finish_reason         = dec.finish_reason;
            if (dec.finished()) {
                ctx.decision_finished = true;
                ctx.final_reason      = dec.finish_reason;
            } else {
                pcr.next_max_spec_width = compute_next_spec_cap(ctx, end_pos);
            }
        }
    };

    auto drain_completed = [&] {
        const auto completed = scheduler.take_completed();
        for (const auto& info : completed) {
            auto it = active_requests.find(info.request_id);
            if (it == active_requests.end()) continue;
            BatchedRequestContext& ctx = it->second;

            if (ctx.timed_out) {
                ctx.rq->fail(std::make_exception_ptr(
                    RequestError(RequestErrorKind::QueueTimeout,
                                 "inference request expired while waiting in the queue")));
                active_requests.erase(it);
                continue;
            }
            if (info.finish_reason == FinishReason::ContextCapacity && !ctx.first_token_sent) {
                ctx.rq->fail(std::make_exception_ptr(
                    RequestError(RequestErrorKind::ContextLengthExceeded,
                                 "request exceeded KV cache pool capacity")));
                active_requests.erase(it);
                continue;
            }
            if (!ctx.decision_finished) {
                const text::OutputDecision term = ctx.session.preview_terminal(info.finish_reason);
                publish_ctx_output(ctx, ctx.session.commit_preview());
                ctx.final_reason      = term.finish_reason;
                ctx.decision_finished = true;
            }

            const auto t_end                 = Clock::now();
            ctx.result.generated_token_ids   = std::move(ctx.generated);
            ctx.result.finish_reason         = ctx.final_reason;
            ctx.result.matched_stop_string   = ctx.session.matched_stop_string();
            ctx.result.tool_calls            = ctx.session.take_tool_calls();
            ctx.result.tool_call_parse       = ctx.session.tool_call_parse_diagnostics();
            ctx.result.reasoning_tokens      = ctx.session.reasoning_tokens();
            ctx.result.thinking              = ctx.session.thinking_stats();
            ctx.result.timings.prefill_seconds = ctx.prefill_accum_s;
            ctx.result.timings.decode_seconds  = ctx.decode_accum_s;
            if (ctx.first_token_sent) {
                ctx.result.timings.generation_wall_seconds = seconds_between(ctx.t_first, t_end);
            }
            ctx.result.timings.total_seconds =
                ctx.rq->preparation.seconds + seconds_between(ctx.rq->submitted, t_end);
            ctx.rq->finish(std::move(ctx.result));
            active_requests.erase(it);
        }
    };

    auto drain_inbox = [&] {
        std::deque<std::shared_ptr<RequestState>> incoming;
        {
            std::lock_guard lock(mu);
            incoming.swap(queue);
        }
        const auto now = Clock::now();
        for (auto& rq : incoming) {
            std::uint64_t req_id = 0;
            try {
                if (rq->cancelled.load()) {
                    GenerationResult res;
                    res.prompt                     = rq->summary;
                    res.thinking.configured_budget = rq->options.execution.thinking.budget;
                    res.speculative.backend        = options.speculative.backend;
                    res.timings.prepare_seconds    = rq->preparation.seconds;
                    res.timings.total_seconds =
                        rq->preparation.seconds + seconds_between(rq->submitted, now);
                    res.finish_reason = FinishReason::Cancelled;
                    rq->finish(std::move(res));
                    continue;
                }
                if (now > rq->deadline) {
                    rq->fail(std::make_exception_ptr(
                        RequestError(RequestErrorKind::QueueTimeout,
                                     "inference request expired while waiting in the queue")));
                    continue;
                }
                const auto n = static_cast<std::int32_t>(rq->prompt.token_ids.size());
                if (n == 0) {
                    rq->fail(std::make_exception_ptr(
                        RequestError(RequestErrorKind::InvalidRequest, "prompt is empty")));
                    continue;
                }
                if (n >= capacity) {
                    rq->fail(std::make_exception_ptr(RequestError(
                        RequestErrorKind::ContextLengthExceeded,
                        "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                            std::to_string(capacity))));
                    continue;
                }
                if (rq->prompt.has_vision() && !rt_->has_vision()) {
                    rq->fail(std::make_exception_ptr(RequestError(
                        RequestErrorKind::InvalidRequest,
                        "vision encoder is not loaded for multimodal prompt")));
                    continue;
                }

                const std::uint32_t requested = rq->options.execution.requested_output_tokens;
                const auto room               = static_cast<std::uint32_t>(capacity - n);
                const std::uint32_t effective = std::min(requested, room);
                const FinishReason limit_reason =
                    requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

                text::OutputSession session = frontend.make_output_session(
                    rq->prompt, rq->options.stop, rq->options.output, rq->options.execution.thinking);
                try {
                    session.validate_generation_capacity(effective);
                } catch (const std::invalid_argument& error) {
                    rq->fail(std::make_exception_ptr(RequestError(
                        RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what())));
                    continue;
                }

                cache::RequestSpec spec;
                spec.prompt_tokens      = rq->prompt.token_ids;
                spec.page_vision_hashes = compute_page_vision_hashes(rq->prompt);
                spec.max_new_tokens     = effective;
                spec.sampling           = rq->sampling;
                spec.stop_tokens.clear();  // OutputSession is authoritative for all stop semantics.
                spec.allow_prefix_reuse =
                    rq->prompt.allow_prefix_reuse && rq->options.execution.allow_prefix_reuse;
                spec.enable_dflash = enable_spec;
                spec.rope_delta    = rq->prompt.mrope_delta;
                spec.has_vision    = rq->prompt.has_vision();

                BatchedRequestContext ctx;
                ctx.rq                                 = rq;
                ctx.session                            = std::move(session);
                ctx.effective_max_tokens               = effective;
                ctx.limit_reason                       = limit_reason;
                ctx.t_begin                            = now;
                ctx.result.prompt                      = ctx.rq->summary;
                ctx.result.thinking.configured_budget  = ctx.rq->options.execution.thinking.budget;
                ctx.result.speculative.backend         = options.speculative.backend;
                ctx.result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
                ctx.result.timings.prepare_seconds     = ctx.rq->preparation.seconds;
                req_id = scheduler.submit_request(std::move(spec));
                ctx.req_id = req_id;
                active_requests.emplace(req_id, std::move(ctx));
            } catch (...) {
                rq->fail(std::current_exception());
                if (req_id) (void)scheduler.cancel_request(req_id);
            }
        }
    };

    const int burst_quiet_ms = [] {
        const char* env = std::getenv("QWENGINE_BURST_QUIET_MS");
        if (env == nullptr || env[0] == '\0') return 4;
        return std::clamp(std::atoi(env), 0, 25);
    }();
    const int burst_max_ms = [] {
        const char* env = std::getenv("QWENGINE_BURST_MAX_MS");
        if (env == nullptr || env[0] == '\0') return 16;
        return std::clamp(std::atoi(env), 0, 50);
    }();
    const int idle_min_coalesce_us = [] {
        const char* env = std::getenv("QWENGINE_IDLE_MIN_COALESCE_US");
        if (env == nullptr || env[0] == '\0') return 500;
        return std::clamp(std::atoi(env), 0, 10000);
    }();
    const std::size_t coalesce_cap = static_cast<std::size_t>(std::max<int>(1, sched_cfg.max_running));
    std::vector<cache::StepPlan::CheckpointOp> pending_extra_ops;

    auto flush_pending_extra_ops = [&] {
        if (pending_extra_ops.empty()) return;
        cache::StepPlan flush_plan;
        flush_plan.kind    = cache::StepPlan::Kind::Idle;
        flush_plan.pre_ops = std::move(pending_extra_ops);
        pending_extra_ops.clear();
        if (comm != nullptr) {
            send_control_frame(comm, flush_plan.serialize());
        }
        execute_checkpoint_ops(flush_plan.pre_ops, nullptr, rt_->stream());
        CUDA_CHECK(cudaStreamSynchronize(rt_->stream()));
    };

    std::uint64_t step_counter = 0;
    for (;;) {
        try {
            drain_inbox();

            // Propagate cancellations and waiting queue timeouts into Scheduler.
            const auto now = Clock::now();
            for (auto& [req_id, ctx] : active_requests) {
                if (ctx.rq->cancelled.load()) {
                    (void)scheduler.cancel_request(req_id);
                } else if (!ctx.started_prefill && now > ctx.rq->deadline) {
                    ctx.timed_out = true;
                    (void)scheduler.cancel_request(req_id);
                }
            }
            drain_completed();

            if (scheduler.empty()) {
                batch_runner_->finish_pending_tail();
                flush_pending_extra_ops();
                publish_batched_stats(radix_tree, scheduler);
                std::unique_lock lock(mu);
                cv.wait(lock, [this] { return stopping || !queue.empty(); });
                if (stopping) break;
                if (queue.size() < coalesce_cap && (idle_min_coalesce_us > 0 || burst_max_ms > 0)) {
                    const auto t_wake = Clock::now();
                    const auto hard_deadline =
                        t_wake + std::chrono::milliseconds(std::max<int>(burst_max_ms, 1));
                    // Phase 1: tiny 0.5 ms probe so c=1 suffers near-zero latency while a burst reveals
                    // itself (either a 2nd queued request or another HTTP thread inside prepare_impl).
                    if (idle_min_coalesce_us > 0 && queue.size() == 1u &&
                        in_flight_prep.load(std::memory_order_acquire) == 0u) {
                        const auto probe_deadline =
                            std::min(hard_deadline, t_wake + std::chrono::microseconds(idle_min_coalesce_us));
                        cv.wait_until(lock, probe_deadline, [this] {
                            return stopping || queue.size() >= 2u ||
                                   in_flight_prep.load(std::memory_order_acquire) > 0u;
                        });
                    }
                    // Phase 2: once a burst is detected (>=2 queued or concurrent prepare_impl), slide
                    // a short quiet-gap window until arrivals settle or hard_deadline / cap is hit.
                    if (!stopping && burst_max_ms > 0 && queue.size() < coalesce_cap &&
                        (queue.size() >= 2u || in_flight_prep.load(std::memory_order_acquire) > 0u)) {
                        for (;;) {
                            const auto now_c = Clock::now();
                            if (stopping || queue.size() >= coalesce_cap || now_c >= hard_deadline) {
                                break;
                            }
                            if (in_flight_prep.load(std::memory_order_acquire) > 0u) {
                                cv.wait_until(lock, hard_deadline, [this, coalesce_cap] {
                                    return stopping || queue.size() >= coalesce_cap ||
                                           in_flight_prep.load(std::memory_order_acquire) == 0u;
                                });
                                continue;
                            }
                            if (burst_quiet_ms <= 0) break;
                            const std::size_t q_before = queue.size();
                            const auto quiet_deadline =
                                std::min(hard_deadline, now_c + std::chrono::milliseconds(burst_quiet_ms));
                            const bool grew = cv.wait_until(lock, quiet_deadline, [this, q_before] {
                                return stopping || queue.size() > q_before ||
                                       in_flight_prep.load(std::memory_order_acquire) > 0u;
                            });
                            if (!grew) break;
                        }
                    }
                }
                if (stopping) break;
                continue;
            }
            {
                std::lock_guard lock(mu);
                if (stopping) break;
            }

            cache::StepPlan plan = scheduler.next_step();
            drain_completed();
            if (plan.kind == cache::StepPlan::Kind::Idle) {
                continue;
            }

            if (!pending_extra_ops.empty()) {
                plan.pre_ops.insert(plan.pre_ops.begin(), pending_extra_ops.begin(),
                                    pending_extra_ops.end());
                pending_extra_ops.clear();
            }

            auto forced_token = [&](std::uint64_t id) -> TokenId {
                const auto& ctx = active_requests.at(id);
                return ctx.control_tokens_full.empty() ? -1 : ctx.control_tokens_full.at(ctx.control_cursor);
            };
            if (plan.kind == cache::StepPlan::Kind::PrefillChunk && plan.prefill.is_final_chunk) {
                plan.prefill.forced_token = forced_token(plan.prefill.request_id);
            }
            for (auto& pf : plan.prefill_batch) {
                if (pf.is_final_chunk) pf.forced_token = forced_token(pf.request_id);
            }
            for (auto& entry : plan.decode_entries) {
                entry.forced_token = forced_token(entry.request_id);
                if (entry.forced_token >= 0) entry.spec_width = 1;
            }
            if (comm != nullptr) {
                send_control_frame(comm, plan.serialize());
            }

            if (plan.kind == cache::StepPlan::Kind::PrefillChunk) {
                auto& ctx = active_requests.at(plan.prefill.request_id);
                if (!ctx.started_prefill) {
                    ctx.started_prefill              = true;
                    ctx.t_begin                      = Clock::now();
                    const std::uint32_t reused       = plan.prefill.start_pos;
                    ctx.result.reused_prompt_tokens  = reused;
                    ++local_.requests;
                    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);
                    if (reused > 0) ++local_.snapshot_restores;
                    if (!ctx.start_event_sent) {
                        ctx.start_event_sent = true;
                        if (ctx.rq->streaming()) {
                            Event start;
                            start.kind  = Event::Kind::Start;
                            start.start = GenerationStart{ctx.rq->summary, reused};
                            ctx.rq->push(std::move(start));
                        }
                        push_ctx_progress(ctx, reused);
                    }
                }

                std::optional<VisionChunkSideband> vision_sb;
                if (ctx.rq->prompt.has_vision()) {
                    vision_sb = build_vision_chunk_sideband(
                        ctx.rq->prompt, plan.prefill.start_pos,
                        static_cast<std::uint32_t>(plan.prefill.tokens.size()));
                }
                if (comm != nullptr) {
                    const std::uint8_t has_vis = vision_sb.has_value() ? 1u : 0u;
                    comm->send_control(&has_vis, sizeof(has_vis));
                    if (vision_sb.has_value()) {
                        send_control_frame(comm, serialize_vision_sideband(*vision_sb));
                    }
                }

                const std::uint32_t end_pos =
                    plan.prefill.start_pos + static_cast<std::uint32_t>(plan.prefill.tokens.size());
                cache::PrefillChunkResult pcr;
                pcr.request_id       = plan.prefill.request_id;
                bool early_published = false;
                auto publish_chunk_first = [&](std::int32_t tok) {
                    if (end_pos <= ctx.rq->summary.prompt_tokens) {
                        push_ctx_progress(ctx, end_pos);
                    }
                    consume_first_token(ctx, tok, end_pos, Clock::now(), pcr);
                    early_published = true;
                };

                std::int32_t first_token = 0;
                const double secs = execute_step_plan(
                    plan, vision_sb ? &(*vision_sb) : nullptr, &first_token, nullptr, nullptr,
                    plan.prefill.is_final_chunk ? std::function<void(std::int32_t)>(publish_chunk_first)
                                                : std::function<void(std::int32_t)>{});
                ctx.prefill_accum_s += secs;
                local_.prefill_seconds += secs;
                local_.computed_prefill_tokens +=
                    static_cast<std::uint64_t>(plan.prefill.tokens.size());

                if (!plan.prefill.is_final_chunk) {
                    if (end_pos <= ctx.rq->summary.prompt_tokens) {
                        push_ctx_progress(ctx, end_pos);
                    }
                } else {
                    if (!early_published) {
                        publish_chunk_first(first_token);
                    }
                    ctx.result.timings.prefill_seconds = ctx.prefill_accum_s;
                }
                scheduler.finish_prefill_chunk(pcr);
                drain_completed();
            } else if (plan.kind == cache::StepPlan::Kind::PrefillBatch) {
                for (const auto& pf : plan.prefill_batch) {
                    auto& ctx = active_requests.at(pf.request_id);
                    if (!ctx.started_prefill) {
                        ctx.started_prefill             = true;
                        ctx.t_begin                     = Clock::now();
                        const std::uint32_t reused      = pf.start_pos;
                        ctx.result.reused_prompt_tokens = reused;
                        ++local_.requests;
                        local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);
                        if (reused > 0) ++local_.snapshot_restores;
                        if (!ctx.start_event_sent) {
                            ctx.start_event_sent = true;
                            if (ctx.rq->streaming()) {
                                Event start;
                                start.kind  = Event::Kind::Start;
                                start.start = GenerationStart{ctx.rq->summary, reused};
                                ctx.rq->push(std::move(start));
                            }
                            push_ctx_progress(ctx, reused);
                        }
                    }
                }

                std::vector<cache::PrefillChunkResult> pcrs;
                pcrs.reserve(plan.prefill_batch.size());
                bool early_published = false;
                auto publish_batch_first = [&](std::span<const std::int32_t> toks) {
                    const auto t_first_now = Clock::now();
                    pcrs.clear();
                    for (std::size_t i = 0; i < plan.prefill_batch.size(); ++i) {
                        const auto& pf = plan.prefill_batch[i];
                        auto& ctx      = active_requests.at(pf.request_id);
                        const std::uint32_t end_pos =
                            pf.start_pos + static_cast<std::uint32_t>(pf.tokens.size());
                        if (end_pos <= ctx.rq->summary.prompt_tokens) {
                            push_ctx_progress(ctx, end_pos);
                        }

                        cache::PrefillChunkResult pcr;
                        pcr.request_id = pf.request_id;
                        if (pf.is_final_chunk) {
                            consume_first_token(ctx, toks[i], end_pos, t_first_now, pcr);
                        }
                        pcrs.push_back(std::move(pcr));
                    }
                    early_published = true;
                };

                std::vector<std::int32_t> batch_first_tokens;
                const double secs = execute_step_plan(
                    plan, nullptr, nullptr, nullptr, &batch_first_tokens, {}, publish_batch_first);
                local_.prefill_seconds += secs;

                if (!early_published) {
                    publish_batch_first(batch_first_tokens);
                }
                for (std::size_t i = 0; i < plan.prefill_batch.size(); ++i) {
                    const auto& pf = plan.prefill_batch[i];
                    auto& ctx      = active_requests.at(pf.request_id);
                    ctx.prefill_accum_s += secs;
                    ctx.result.timings.prefill_seconds = ctx.prefill_accum_s;
                    local_.computed_prefill_tokens +=
                        static_cast<std::uint64_t>(pf.tokens.size());
                }
                scheduler.finish_prefill_batch(pcrs);
                drain_completed();
            } else if (plan.kind == cache::StepPlan::Kind::DecodeBatch) {
                std::vector<model::BatchDecodeOutput> outputs;
                const double wall_secs = execute_step_plan(plan, nullptr, nullptr, &outputs);
                ++local_.decode_steps;
                local_.decode_seconds += wall_secs;

                std::vector<cache::DecodeStepResult> results;
                results.reserve(plan.decode_entries.size());

                for (std::size_t i = 0; i < plan.decode_entries.size(); ++i) {
                    const auto& entry = plan.decode_entries[i];
                    const auto& out   = outputs[i];
                    auto& ctx         = active_requests.at(entry.request_id);

                    ctx.decode_accum_s += out.seconds;
                    local_.committed_decode_tokens += static_cast<std::uint64_t>(out.accepted_count);

                    ++ctx.result.speculative.rounds;
                    if (out.drafts_verified > 0) {
                        const int drafted = out.drafts_verified;
                        if (out.used_lookup) {
                            ++ctx.result.speculative.lookup_rounds;
                            ctx.result.speculative.lookup_drafted +=
                                static_cast<std::uint64_t>(drafted);
                            ctx.result.speculative.lookup_accepted +=
                                static_cast<std::uint64_t>(out.drafts_accepted);
                            ++local_.lookup_rounds;
                            local_.lookup_drafted_tokens += static_cast<std::uint64_t>(drafted);
                            local_.lookup_accepted_tokens +=
                                static_cast<std::uint64_t>(out.drafts_accepted);
                        } else {
                            ++ctx.result.speculative.mtp_rounds;
                            ctx.result.speculative.mtp_drafted +=
                                static_cast<std::uint64_t>(drafted);
                            ctx.result.speculative.mtp_accepted +=
                                static_cast<std::uint64_t>(out.drafts_accepted);
                            ++local_.mtp_rounds;
                            local_.mtp_drafted_tokens += static_cast<std::uint64_t>(drafted);
                            local_.mtp_accepted_tokens +=
                                static_cast<std::uint64_t>(out.drafts_accepted);
                        }
                        ctx.result.speculative.drafted_tokens +=
                            static_cast<std::uint64_t>(drafted);
                        ctx.result.speculative.accepted_tokens +=
                            static_cast<std::uint64_t>(out.drafts_accepted);
                        for (int p = 0; p < std::min(out.drafts_accepted, kMaxPositionStats); ++p) {
                            ++ctx.result.speculative
                                  .accepted_per_position[static_cast<std::size_t>(p)];
                        }
                    } else {
                        ++ctx.result.speculative.plain_steps;
                    }

                    cache::DecodeStepResult dsr;
                    dsr.request_id = entry.request_id;
                    const std::uint32_t pos_after =
                        entry.pos + static_cast<std::uint32_t>(out.accepted_count);

                    if (!ctx.control_tokens_full.empty()) {
                        dsr.accepted_tokens = {out.accepted_tokens[0]};
                        consume_control(ctx, pos_after, dsr);
                    } else {
                        const std::uint32_t rem =
                            ctx.effective_max_tokens > ctx.generated.size()
                                ? static_cast<std::uint32_t>(ctx.effective_max_tokens -
                                                             ctx.generated.size())
                                : 0u;
                        const text::OutputDecision dec =
                            ctx.session.preview_model(out.tokens(), rem, ctx.limit_reason);
                        publish_ctx_output(ctx, ctx.session.commit_preview());
                        ctx.generated.insert(
                            ctx.generated.end(), out.accepted_tokens,
                            out.accepted_tokens + static_cast<std::ptrdiff_t>(dec.accepted_tokens));
                        push_ctx_timing(ctx);

                        dsr.accepted_tokens.assign(
                            out.accepted_tokens,
                            out.accepted_tokens + static_cast<std::ptrdiff_t>(dec.accepted_tokens));
                        dsr.allow_gen_end_checkpoint =
                            (static_cast<std::int32_t>(dec.accepted_tokens) == out.accepted_count);

                        if (dec.continuation == text::ContinuationAction::ApplyTargetControl) {
                            const auto ctrl = ctx.session.pending_control_tokens();
                            ctx.control_tokens_full.assign(ctrl.begin(), ctrl.end());
                            ctx.control_cursor      = 0;
                            dsr.next_max_spec_width = 1;
                        } else if (dec.finished()) {
                            dsr.finished          = true;
                            dsr.finish_reason     = dec.finish_reason;
                            ctx.decision_finished = true;
                            ctx.final_reason      = dec.finish_reason;
                        } else {
                            const std::uint32_t rem_after =
                                ctx.effective_max_tokens > ctx.generated.size()
                                    ? static_cast<std::uint32_t>(ctx.effective_max_tokens -
                                                                 ctx.generated.size())
                                    : 0u;
                            const std::uint32_t model_rem =
                                ctx.session.model_token_budget_remaining(rem_after);
                            if (model_rem == 0u ||
                                pos_after + 1u > static_cast<std::uint32_t>(capacity)) {
                                const auto term =
                                    ctx.session.preview_terminal(FinishReason::ContextCapacity);
                                publish_ctx_output(ctx, ctx.session.commit_preview());
                                dsr.finished          = true;
                                dsr.finish_reason     = term.finish_reason;
                                ctx.decision_finished = true;
                                ctx.final_reason      = term.finish_reason;
                            } else {
                                dsr.next_max_spec_width = compute_next_spec_cap(ctx, pos_after);
                            }
                        }
                    }
                    results.push_back(std::move(dsr));
                }

                auto extra_ops = scheduler.finish_decode_step(results);
                if (!extra_ops.empty()) {
                    pending_extra_ops.insert(pending_extra_ops.end(), extra_ops.begin(),
                                             extra_ops.end());
                }
                drain_completed();
            }
        } catch (const std::exception& error) {
            spdlog::error("batched engine step failed: {}", error.what());
            if (comm) comm->abort_control();
            auto ex = std::current_exception();
            for (auto& [id, ctx] : active_requests) {
                ctx.rq->fail(ex);
            }
            active_requests.clear();
            break;
        }

        if (++step_counter % 8u == 0u || active_requests.empty()) {
            publish_batched_stats(radix_tree, scheduler);
        }
    }

    // Signal Rank 1 cleanly on shutdown.
    if (comm != nullptr) {
        try {
            cache::StepPlan shutdown_plan;
            shutdown_plan.kind = cache::StepPlan::Kind::Shutdown;
            send_control_frame(comm, shutdown_plan.serialize());
        } catch (...) {
        }
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        active    = false;
        abandoned.swap(queue);
    }
    const auto shutdown_ex = std::make_exception_ptr(
        RequestError(RequestErrorKind::Unavailable, "engine is shutting down"));
    for (auto& [id, ctx] : active_requests) {
        ctx.rq->fail(shutdown_ex);
    }
    active_requests.clear();
    for (auto& request : abandoned) {
        request->fail(shutdown_ex);
    }
}

void Engine::Impl::run_batched_rank1() {
    comm::RdmaTransport* const comm = rt_->comm();
    if (comm == nullptr) {
        spdlog::error("rank 1 worker missing RDMA transport");
        std::lock_guard lock(mu);
        available = false;
        return;
    }

    for (;;) {
        {
            std::lock_guard lock(mu);
            if (stopping) break;
        }
        std::vector<std::uint8_t> frame;
        try {
            frame = recv_control_frame(comm);
        } catch (const std::exception& error) {
            spdlog::info("rank 1 control channel closed: {}", error.what());
            break;
        }

        try {
            const auto plan = cache::StepPlan::deserialize(frame);
            if (plan.kind == cache::StepPlan::Kind::Shutdown) {
                batch_runner_->finish_pending_tail();
                spdlog::info("rank 1 received shutdown plan");
                break;
            }
            if (plan.kind == cache::StepPlan::Kind::Idle) {
                if (!plan.pre_ops.empty()) {
                    execute_checkpoint_ops(plan.pre_ops, nullptr, rt_->stream());
                    CUDA_CHECK(cudaStreamSynchronize(rt_->stream()));
                }
                continue;
            }

            if (plan.kind == cache::StepPlan::Kind::PrefillChunk) {
                std::uint8_t has_vis = 0u;
                comm->recv_control(&has_vis, sizeof(has_vis));
                std::optional<VisionChunkSideband> vision_sb;
                if (has_vis != 0u) {
                    const auto sb_bytes = recv_control_frame(comm);
                    vision_sb           = deserialize_vision_sideband(sb_bytes, plan.prefill.tokens.size());
                }
                (void)execute_step_plan(plan, vision_sb ? &(*vision_sb) : nullptr, nullptr, nullptr);
            } else if (plan.kind == cache::StepPlan::Kind::PrefillBatch) {
                (void)execute_step_plan(plan, nullptr, nullptr, nullptr, nullptr);
            } else if (plan.kind == cache::StepPlan::Kind::DecodeBatch) {
                (void)execute_step_plan(plan, nullptr, nullptr, nullptr);
            }
        } catch (const std::exception& error) {
            spdlog::error("rank 1 step execution failed: {}", error.what());
            comm->abort_control();
            break;
        }
    }

    std::lock_guard lock(mu);
    available = false;
    active    = false;
}

void Engine::Impl::run_single() {
    for (;;) {
        std::shared_ptr<RequestState> request;
        {
            std::unique_lock lock(mu);
            cv.wait(lock, [this] { return stopping || !queue.empty(); });
            if (stopping) break;
            request = std::move(queue.front());
            queue.pop_front();
            active  = true;
            current = request;
        }
        try {
            process(*request);
        } catch (...) {
            request->fail(std::current_exception());
        }
        publish_stats();
        std::lock_guard lock(mu);
        active = false;
        current.reset();
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        batch_runner_.reset();
        runner_.reset();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    ready->set_value();

    if (multi_mode && options.tp_size > 1 && options.tp_rank > 0) {
        run_batched_rank1();
    } else if (multi_mode) {
        run_batched_rank0();
    } else {
        run_single();
    }

    batch_runner_.reset();
    runner_.reset();
    std::unique_ptr<model::ModelRuntime> retiring;
    {
        std::lock_guard lock(mu);
        retiring = std::move(rt_);
    }
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    memory.snapshot_occupied    = sessions_->occupied();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes() + sessions_->pinned_bytes();
}

void Engine::Impl::process(RequestState& rq) {
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget = rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested   = rq.options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    apply_draft_shape(sampling);
    runner_->set_sampling(sampling);

    // Session reuse.
    std::int32_t reused = 0;
    try {
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse &&
            !rq.prompt.has_vision()) {
            const std::size_t lcp = engine::common_prefix(seq_, prompt);
            reused                = sessions_->restore_best(*rt_, lcp, prompt.size());
        }
        if (reused == 0) {
            rt_->reset_sequence();
            sessions_->clear();
        } else {
            ++local_.snapshot_restores;
            sessions_->drop_above(reused);
            rt_->reset_dflash_supplement(
                std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
            spdlog::info("reused {} tokens", reused);
        }
    } catch (...) {
        seq_.clear();
        sessions_->clear();
        throw;
    }
    seq_.assign(prompt.begin(), prompt.end());
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        publish(session.commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        return decision;
    };

    text::OutputDecision decision;
    try {
        // Prefill.
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && position % engine::kSnapshotInterval == 0) {
                sessions_->take(*rt_);
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
        };
        try {
            model::EncodedVisionBatch encoded_vision;
            model::VisionPrefillInput vpi{};
            const model::VisionPrefillInput* vpi_ptr = nullptr;
            if (rq.prompt.has_vision()) {
                if (!rt_->has_vision()) {
                    throw RequestError(RequestErrorKind::InvalidRequest,
                                       "vision encoder is not loaded for multimodal prompt");
                }
                std::vector<model::VisionImageInput> imgs;
                imgs.reserve(rq.prompt.images.size());
                for (const auto& pi : rq.prompt.images) {
                    model::VisionImageInput vii;
                    vii.grid_h       = pi.image.grid_h;
                    vii.grid_w       = pi.image.grid_w;
                    vii.patches      = pi.image.patches_bf16.data();
                    vii.token_offset = pi.token_offset;
                    vii.token_count  = pi.token_count;
                    imgs.push_back(vii);
                }
                encoded_vision          = rt_->encode_vision(imgs, reused);
                vpi.mrope_t             = rq.prompt.mrope_t.data();
                vpi.mrope_h             = rq.prompt.mrope_h.data();
                vpi.mrope_w             = rq.prompt.mrope_w.data();
                vpi.prompt_len          = n;
                vpi.rope_delta          = rq.prompt.mrope_delta;
                vpi.vision_embeds       = encoded_vision.embeds;
                vpi.vision_token_pos    = encoded_vision.token_positions.data();
                vpi.total_vision_tokens = static_cast<std::int32_t>(encoded_vision.token_positions.size());
                vpi_ptr                 = &vpi;
            }
            rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(reused)),
                         &hooks, std::nullopt, vpi_ptr);
        } catch (const PrefillCancelled& cancelled) {
            seq_.resize(std::size_t(cancelled.position) + 1);
            sessions_->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - reused);
        sessions_->take(*rt_);  // prompt end

        model::StepResult step         = runner_->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        seq_.push_back(anchor);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        std::array<float, model::kStepMaxTokens> mtp_conf{};
        std::copy(std::begin(step.mtp_conf), std::end(step.mtp_conf), mtp_conf.begin());
        std::array<float, model::kStepMaxTokens> mtp_conf_expected{};
        std::copy(std::begin(step.mtp_conf_expected), std::end(step.mtp_conf_expected),
                  mtp_conf_expected.begin());
        int mtp_available = step.mtp_count;
        decision          = feed(std::span<const TokenId>(&anchor, 1));

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        const auto t_decode = Clock::now();
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) {
                controller_->record_step(timed.width, timed.seconds, 0.0);
            }
            timed.width = 0;
        };
        while (!decision.finished()) {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = runner_->step(token, {});
                    ++local_.decode_steps;
                    controller_->record_step(1, r.seconds, 0.0);
                }
                seq_.insert(seq_.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                publish(session.commit_preview());
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(lookup_.propose(
                    seq_, std::span<TokenId>(look.data(), std::size_t(kmax))));
                if (look_n > 0) look_p = std::exp(lookup_.log_probability());
            }
            const engine::SpecDecision choice =
                controller_->decide(std::min(mtp_available, kmax), look_n, look_p, 0,
                                    std::span<const float>(mtp_conf.data(), std::size_t(mtp_available)),
                                    std::span<const float>(mtp_conf_expected.data(),
                                                           std::size_t(mtp_available)));
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const model::StepResult r =
                runner_->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            const int width = 1 + choice.k;
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (look_n > 0) lookup_.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                controller_->record_mtp_outcome(choice.k, r.accepted);
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(choice.k);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(choice.k);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                controller_->record_lookup_outcome(0, choice.k, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(choice.k);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(choice.k);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                controller_->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens += std::uint64_t(choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            seq_.insert(seq_.end(), licensed.begin(), licensed.end());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            std::copy(std::begin(r.mtp_conf), std::end(r.mtp_conf), mtp_conf.begin());
            std::copy(std::begin(r.mtp_conf_expected), std::end(r.mtp_conf_expected),
                      mtp_conf_expected.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
        sessions_->take(*rt_);  // generation end
    } catch (...) {
        seq_.clear();
        sessions_->clear();
        throw;
    }

    result.generated_token_ids = std::move(generated);
    result.finish_reason       = decision.finish_reason;
    result.matched_stop_string = session.matched_stop_string();
    result.tool_calls          = session.take_tool_calls();
    result.tool_call_parse     = session.tool_call_parse_diagnostics();
    result.reasoning_tokens    = session.reasoning_tokens();
    result.thinking            = session.thinking_stats();
    result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(result));
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}

    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        auto next_poll = Clock::now();
        std::unique_lock lock(st.mu);
        for (;;) {
            if (!st.done && Clock::now() >= next_poll) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                next_poll = Clock::now() + std::chrono::milliseconds(20);
                lock.lock();
            }
            if (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
                continue;
            }
            if (st.done) break;
            st.cv.wait_until(lock, next_poll, [&] { return st.done || !st.events.empty(); });
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size()),
                                  impl->text.image_tokens};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size()), 0u};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options; }

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats = impl_->stats;
    if (impl_->multi_mode) {
        stats.waiting_requests += static_cast<std::uint32_t>(impl_->queue.size());
        stats.active_request = (stats.running_requests > 0);
    } else {
        stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
        stats.active_request   = impl_->active;
    }
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

void Engine::note_prepare_begin() const noexcept {
    if (impl_) {
        impl_->in_flight_prep.fetch_add(1u, std::memory_order_acq_rel);
    }
}

void Engine::note_prepare_end() const noexcept {
    if (!impl_) return;
    if (impl_->in_flight_prep.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        std::lock_guard lock(impl_->mu);
        impl_->cv.notify_one();
    }
}

}  // namespace qwengine
