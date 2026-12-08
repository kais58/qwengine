// Number parsing adapted from cinference:src/serve/serve_options.cpp @ 383e5db. See NOTICE.
#include "serve/cli_common.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace qwengine::serve {

LogLevel parse_log_level(std::string_view value) {
    if (value == "trace") return LogLevel::Trace;
    if (value == "debug") return LogLevel::Debug;
    if (value == "info") return LogLevel::Info;
    if (value == "warning" || value == "warn") return LogLevel::Warning;
    if (value == "error") return LogLevel::Error;
    if (value == "critical") return LogLevel::Critical;
    if (value == "off") return LogLevel::Off;
    throw std::invalid_argument("invalid log level: " + std::string(value));
}

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    errno            = 0;
    const long value = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

KvCacheStorage parse_kv_storage(std::string_view value) {
    if (value == "k8v8") return KvCacheStorage::K8V8;
    if (value == "k8v4") return KvCacheStorage::K8V4;
    if (value == "bf16") return KvCacheStorage::BF16;
    throw std::invalid_argument("invalid --kv (expected k8v8|k8v4|bf16): " + std::string(value));
}

SpeculativeBackend parse_spec_backend(std::string_view value) {
    if (value == "auto") return SpeculativeBackend::Auto;
    if (value == "mtp") return SpeculativeBackend::Mtp;
    if (value == "dflash") return SpeculativeBackend::DFlash;
    if (value == "lookup") return SpeculativeBackend::Lookup;
    if (value == "none") return SpeculativeBackend::None;
    throw std::invalid_argument("invalid --spec (expected auto|mtp|dflash|lookup|none): " +
                                std::string(value));
}

bool parse_dense_bf16(std::string_view value) {
    if (value == "fp8") return false;
    if (value == "bf16") return true;
    throw std::invalid_argument("invalid --dense (expected fp8|bf16): " + std::string(value));
}

namespace {

std::uint32_t parse_u32(const char* text, const char* label) {
    return static_cast<std::uint32_t>(parse_nonnegative_int(text, label));
}

} // namespace

bool parse_engine_flag(std::string_view arg, const RequireValue& value, EngineOptions& options) {
    if (arg == "--model-dir" || arg == "--pack") {
        options.model_dir = value(arg == "--pack" ? "--pack" : "--model-dir");
    } else if (arg == "--dflash-dir") {
        options.dflash_dir = value("--dflash-dir");
    } else if (arg == "--dflash-draft-head") {
        options.dflash_use_draft_head = true;
    } else if (arg == "--dflash-full-head") {
        options.dflash_use_draft_head = false;
    } else if (arg == "--loop" || arg == "--loop-dir") {
        options.loop_dir = value(arg == "--loop" ? "--loop" : "--loop-dir");
    } else if (arg == "--loop-depth") {
        const int depth = parse_nonnegative_int(value("--loop-depth"), "loop-depth");
        if (depth < 1 || depth > 8) throw std::invalid_argument("--loop-depth must be in [1,8]");
        options.loop_depth = depth;
    } else if (arg == "--loop-cd-omega" || arg == "--loopcd-omega") {
        options.loop_cd_omega = parse_float_in(
            value(arg == "--loop-cd-omega" ? "--loop-cd-omega" : "--loopcd-omega"),
            "loop-cd-omega", 0.0F, 2.0F);
    } else if (arg == "--loop-cd-ref" || arg == "--loopcd-ref") {
        const std::string_view ref = value(arg == "--loop-cd-ref" ? "--loop-cd-ref" : "--loopcd-ref");
        if (ref == "first") options.loop_cd_ref_first = true;
        else if (ref == "prev") options.loop_cd_ref_first = false;
        else throw std::invalid_argument("invalid --loop-cd-ref (expected first|prev): " +
                                         std::string(ref));
    } else if (arg == "--loop-xhigh-only") {
        options.loop_xhigh_only = true;
    } else if (arg == "--ctx") {
        options.max_context = parse_u32(value("--ctx"), "ctx");
    } else if (arg == "--prefill-chunk") {
        options.prefill_chunk = parse_u32(value("--prefill-chunk"), "prefill-chunk");
    } else if (arg == "--spec") {
        options.speculative.backend = parse_spec_backend(value("--spec"));
    } else if (arg == "--kv") {
        options.kv_cache = parse_kv_storage(value("--kv"));
    } else if (arg == "--dense") {
        options.dense_bf16 = parse_dense_bf16(value("--dense"));
    } else if (arg == "--no-cuda-graph") {
        options.use_cuda_graph = false;
    } else if (arg == "--no-vision") {
        options.enable_vision = false;
    } else if (arg == "--compat-medium-effort") {
        options.compat_medium_effort = true;
    } else if (arg == "--tp-size") {
        options.tp_size = parse_nonnegative_int(value("--tp-size"), "tp-size");
    } else if (arg == "--tp-rank") {
        options.tp_rank = parse_nonnegative_int(value("--tp-rank"), "tp-rank");
    } else if (arg == "--tp-master") {
        options.tp_master_addr = value("--tp-master");
    } else if (arg == "--tp-port") {
        options.tp_master_port = parse_nonnegative_int(value("--tp-port"), "tp-port");
    } else if (arg == "--tp-rail-a") {
        options.tp_rail_a = value("--tp-rail-a");
    } else if (arg == "--tp-rail-b") {
        options.tp_rail_b = value("--tp-rail-b");
    } else if (arg == "--tp-gid") {
        options.tp_gid_index = parse_nonnegative_int(value("--tp-gid"), "tp-gid");
    } else if (arg == "--max-running") {
        options.max_running_requests = parse_u32(value("--max-running"), "max-running");
    } else if (arg == "--checkpoint-interval") {
        options.checkpoint_interval =
            parse_u32(value("--checkpoint-interval"), "checkpoint-interval");
    } else if (arg == "--kv-pages") {
        options.kv_cache_pages = parse_u32(value("--kv-pages"), "kv-pages");
    } else if (arg == "--gdn-checkpoints") {
        options.gdn_checkpoint_slots = parse_u32(value("--gdn-checkpoints"), "gdn-checkpoints");
    } else if (arg == "--read-threads") {
        options.read_threads = parse_nonnegative_int(value("--read-threads"), "read-threads");
    } else if (arg == "--snapshots") {
        options.snapshots = parse_u32(value("--snapshots"), "snapshots");
    } else if (arg == "--device") {
        options.device = parse_nonnegative_int(value("--device"), "device");
    } else if (arg == "--chat-template") {
        options.chat_template_path = value("--chat-template");
    } else {
        return false;
    }
    return true;
}

bool parse_sampling_flag(std::string_view arg, const RequireValue& value,
                         SamplingOverrides& overrides) {
    if (arg == "--temperature") {
        overrides.temperature = parse_float_in(value("--temperature"), "temperature", 0.0F, 2.0F);
    } else if (arg == "--top-p") {
        overrides.top_p = parse_float_in(value("--top-p"), "top-p", 0.0F, 1.0F);
    } else if (arg == "--top-k") {
        const int top_k = parse_nonnegative_int(value("--top-k"), "top-k");
        if (top_k > 20) throw std::invalid_argument("top-k must be in [0,20]");
        overrides.top_k = top_k;
    } else if (arg == "--min-p") {
        overrides.min_p = parse_float_in(value("--min-p"), "min-p", 0.0F, 1.0F);
    } else if (arg == "--presence-penalty") {
        overrides.presence_penalty =
            parse_float_in(value("--presence-penalty"), "presence-penalty", -2.0F, 2.0F);
    } else if (arg == "--frequency-penalty") {
        overrides.frequency_penalty =
            parse_float_in(value("--frequency-penalty"), "frequency-penalty", -2.0F, 2.0F);
    } else if (arg == "--seed") {
        overrides.seed = parse_u64(value("--seed"), "seed");
    } else {
        return false;
    }
    return true;
}

void validate_engine_options(const EngineOptions& options) {
    if (options.model_dir.empty()) throw std::invalid_argument("--model-dir is required");
    if (options.max_context == 0) throw std::invalid_argument("--ctx must be positive");
    if (options.prefill_chunk == 0 || options.prefill_chunk % 8 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 8");
    }
    if (options.read_threads < 1 || options.read_threads > 64) {
        throw std::invalid_argument("--read-threads must be in [1,64]");
    }
    if (options.snapshots == 0) throw std::invalid_argument("--snapshots must be positive");
    if (options.tp_size != 1 && options.tp_size != 2) {
        throw std::invalid_argument("--tp-size must be 1 or 2");
    }
    if (options.tp_rank < 0 || options.tp_rank >= options.tp_size) {
        throw std::invalid_argument("--tp-rank must be in [0, tp-size - 1]");
    }
    if (options.tp_master_port <= 0 || options.tp_master_port > 65535) {
        throw std::invalid_argument("--tp-port must be in [1,65535]");
    }
    if (options.tp_gid_index < 0) {
        throw std::invalid_argument("--tp-gid must be non-negative");
    }
    if (options.max_running_requests == 0) {
        throw std::invalid_argument("--max-running must be positive");
    }
    if (options.checkpoint_interval == 0) {
        throw std::invalid_argument("--checkpoint-interval must be positive");
    }
    if (options.loop_xhigh_only) {
        if (options.loop_dir.empty()) {
            throw std::invalid_argument("--loop-xhigh-only requires --loop PATH");
        }
        if (options.loop_depth == 1) {
            throw std::invalid_argument("--loop-xhigh-only cannot be combined with --loop-depth 1");
        }
    }
}

std::string engine_flags_usage() {
    return "  --model-dir PATH          Qwen4-35B-A3B-NVFP4 directory (required; alias --pack)\n"
           "  --dflash-dir PATH         DFlash2 draft checkpoint dir (replaces MTP when set)\n"
           "  --dflash-full-head        use full 248K lm_head for DFlash2 unary top-16 (default: 32K + 512 supplement)\n"
           "  --loop PATH               recurrent-depth loop adapter dir (e.g. Looped-Qwen4-35B-A3B; alias --loop-dir)\n"
           "  --loop-depth N            core loop passes (1=off, 2, 3; default: adapter default)\n"
           "  --loop-cd-omega F         LoopCD-Hidden extrapolation weight [0,2] (default: adapter default)\n"
           "  --loop-cd-ref first|prev  LoopCD-Hidden reference pass (default: adapter default)\n"
           "  --loop-xhigh-only         run T=1 for normal requests; loop only on reasoning_effort=xhigh|max or explicit loop_depth\n"
           "  --ctx N                   max context tokens (default 131072)\n"
           "  --prefill-chunk N         prefill chunk tokens, multiple of 8 (default 4096)\n"
           "  --spec auto|mtp|dflash|lookup|none  speculative decoding source (default auto)\n"
           "  --kv k8v8|k8v4|bf16       KV cache storage (default k8v8)\n"
           "  --dense fp8|bf16          dense weights (bf16 = validation mode; default fp8)\n"
           "  --no-cuda-graph           eager decode steps\n"
           "  --no-vision               disable Qwen4-VL vision encoder (saves ~852 MiB VRAM)\n"
           "  --compat-medium-effort    map reasoning_effort=medium to high (for unpatched benchmarks)\n"
           "  --tp-size N               tensor-parallel world size: 1 or 2 (default 1)\n"
           "  --tp-rank N               tensor-parallel rank: 0 or 1 (default 0)\n"
           "  --tp-master HOST          TP rendezvous master address (default 192.168.100.10)\n"
           "  --tp-port PORT            TP rendezvous port (default 29550)\n"
           "  --tp-rail-a DEV           RDMA rail A device (default rocep1s0f0)\n"
           "  --tp-rail-b DEV           RDMA rail B device (default roceP2p1s0f0)\n"
           "  --tp-gid N                RDMA RoCEv2 GID index (default 3)\n"
           "  --max-running N           max concurrent running requests (default 32)\n"
           "  --checkpoint-interval N   GDN state checkpoint interval in tokens (default 1024)\n"
           "  --kv-pages N              paged KV cache pages (0 = auto-size with >=18 GiB headroom)\n"
           "  --gdn-checkpoints N       GDN checkpoint slots (0 = auto-size)\n"
           "  --read-threads N          safetensors loader threads (default 8)\n"
           "  --snapshots N             session snapshot slots (default 6)\n"
           "  --device N                CUDA device (default 0)\n"
           "  --chat-template FILE      override <model-dir>/tokenizer-compat/chat_template.jinja\n";
}

std::string sampling_flags_usage() {
    return "  --temperature F [0,2]  --top-p F [0,1]  --top-k N [0,20]  --min-p F [0,1]\n"
           "  --presence-penalty F [-2,2]  --frequency-penalty F [-2,2]  --seed N\n";
}

} // namespace qwengine::serve
