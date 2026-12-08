#include "io/ple_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace qwengine::io {
namespace {

std::uint64_t query_mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    std::uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ULL;
    }
    return 0;
}

void pread_exact(int fd, void* dst, std::size_t bytes, std::uint64_t offset,
                 const std::string& label) {
    auto* out        = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done,
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("PleStore: pread failed on " + label + ": " +
                                     std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error("PleStore: unexpected EOF reading " + label);
        }
        done += static_cast<std::size_t>(n);
    }
}

}  // namespace

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1    = history.prev1;
    std::int32_t prev2    = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0     = tokens[t];
        const std::int32_t h1     = prev1;
        const std::int32_t h2     = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row        = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

void ngram_tree_row_ids(const PleParams& p, const std::int32_t* tokens, const std::int32_t* parent,
                        int T, const NgramHistory& history, std::uint64_t* out) {
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int u = 0; u < T; ++u) {
        const std::int32_t x0 = tokens[u];
        const int p1_idx      = (u == 0) ? -1 : parent[u];
        const std::int32_t h1 = (p1_idx < 0) ? history.prev1 : tokens[p1_idx];
        const int p2_idx      = (p1_idx <= 0) ? -1 : parent[p1_idx];
        const std::int32_t h2_raw =
            (p1_idx < 0) ? history.prev2 : ((p2_idx < 0) ? history.prev1 : tokens[p2_idx]);
        const std::int32_t h2     = (h1 == p.eos) ? p.eos : h2_raw;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row        = out + static_cast<std::size_t>(u) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
    }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos) {
    constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
    params_.eos                   = eos;

    auto read_i64 = [&](const std::string& name, std::int64_t* dst, std::size_t count) {
        const auto ref = model.at(name);
        if (ref->dtype != "I64" || ref->bytes != count * sizeof(std::int64_t)) {
            throw std::runtime_error("PleStore: unexpected dtype/size for " + name);
        }
        ref.file->read(*ref.tensor, dst);
    };
    read_i64(std::string(kPrefix) + "layer_multipliers", params_.multipliers, 3);
    read_i64(std::string(kPrefix) + "ngram_heads_vocab_sizes", params_.head_sizes, kNgramHeads);
    read_i64(std::string(kPrefix) + "ngram_heads_offsets", params_.head_offsets, kNgramHeads);

    {
        const std::string ws_name = std::string(kPrefix) + "ngram_embedding.weight_scale";
        const auto ref            = model.at(ws_name);
        if (ref->dtype == "F32" && ref->bytes == sizeof(float)) {
            ref.file->read(*ref.tensor, &params_.weight_scale);
        } else if (ref->dtype == "BF16" && ref->bytes == sizeof(std::uint16_t)) {
            std::uint16_t bits = 0;
            ref.file->read(*ref.tensor, &bits);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&params_.weight_scale, &u, sizeof(float));
        } else {
            throw std::runtime_error("PleStore: unexpected weight_scale dtype/size (" + ref->dtype +
                                     ")");
        }
    }

    // mmap every unique safetensors shard that holds ngram_embedding.shard_0..127.
    std::unordered_map<const SafetensorsFile*, const std::uint8_t*> file_map;
    shard_base_.resize(kNgramShards, nullptr);
    shard_locs_.resize(kNgramShards);
    try {
        for (int s = 0; s < kNgramShards; ++s) {
            const std::string name = std::string(kPrefix) + "ngram_embedding.shard_" +
                                     std::to_string(s) + ".weight";
            const auto ref = model.at(name);
            if (ref->dtype != "F8_E4M3" || ref->shape.size() != 2 ||
                ref->shape[1] != kNgramRowBytes) {
                throw std::runtime_error("PleStore: unexpected shard tensor " + name);
            }
            const auto rows = static_cast<std::uint64_t>(ref->shape[0]);
            if (s == 0) {
                params_.shard_rows = rows;
            } else if (rows != params_.shard_rows) {
                throw std::runtime_error("PleStore: unequal shard row count in " + name);
            }
            shard_locs_[std::size_t(s)] = ShardLocation{ref.file->path(), ref->offset, ref->bytes};
            auto it                     = file_map.find(ref.file);
            if (it == file_map.end()) {
                const std::size_t len = static_cast<std::size_t>(ref.file->file_size());
                void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, ref.file->fd(), 0);
                if (addr == MAP_FAILED) {
                    throw std::runtime_error("PleStore: mmap failed for " +
                                             ref.file->path().string());
                }
                ::madvise(addr, len, MADV_RANDOM);
                mappings_.push_back(MappedFile{ref.file->path(), addr, len});
                it = file_map.emplace(ref.file, static_cast<const std::uint8_t*>(addr)).first;
            }
            shard_base_[std::size_t(s)] = it->second + ref->offset;
        }
    } catch (...) {
        for (const auto& m : mappings_) {
            if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
        }
        mappings_.clear();
        throw;
    }

    params_.total_rows = params_.shard_rows * kNgramShards;
    auto make_fast_div = [](std::uint64_t d) -> FastDivU64 {
        FastDivU64 fd{d, 0};
        if (d >= 2) {
            fd.inv = static_cast<std::uint64_t>((static_cast<unsigned __int128>(1) << 64) / d);
        }
        return fd;
    };
    shard_div_ = make_fast_div(params_.shard_rows);
    for (int h = 0; h < kNgramHeads; ++h) {
        if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
            static_cast<std::uint64_t>(params_.head_offsets[h] + params_.head_sizes[h]) >
                params_.total_rows) {
            throw std::runtime_error("PleStore: head range exceeds total PLE rows");
        }
        head_div_[h] = make_fast_div(static_cast<std::uint64_t>(params_.head_sizes[h]));
    }
}

PleStore::~PleStore() {
    stop_prewarm();
    stop_gather_pool();
    release_host_mappings();
}

void PleStore::read_shard(int s, void* dst) const {
    if (s < 0 || s >= kNgramShards) {
        throw std::out_of_range("PleStore::read_shard: invalid shard index");
    }
    const ShardLocation& loc = shard_locs_[std::size_t(s)];
    const int fd             = ::open(loc.path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("PleStore::read_shard: cannot open " + loc.path.string() + ": " +
                                 std::strerror(errno));
    }
    try {
        pread_exact(fd, dst, static_cast<std::size_t>(loc.bytes), loc.offset, loc.path.string());
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
}

void PleStore::release_host_mappings() {
    stop_prewarm();
    for (const auto& m : mappings_) {
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
    mappings_.clear();
    std::fill(shard_base_.begin(), shard_base_.end(), nullptr);
}

void PleStore::start_background_prewarm() {
    if (mappings_.empty() || prewarm_thread_.joinable()) return;
    int force = -1;
    if (const char* env = std::getenv("QWENGINE_PLE_PREWARM")) {
        if (std::strcmp(env, "0") == 0) force = 0;
        else if (std::strcmp(env, "1") == 0) force = 1;
    }
    if (force == 0) return;

    const std::uint64_t need_bytes = table_bytes() + (8ULL << 30);
    const std::uint64_t avail      = query_mem_available_bytes();
    if (force != 1 && avail < need_bytes) {
        spdlog::info("PLE page-cache prewarm skipped (MemAvailable {:.1f} GiB < {:.1f} GiB)",
                     double(avail) / double(1ULL << 30), double(need_bytes) / double(1ULL << 30));
        return;
    }

    std::vector<std::pair<std::filesystem::path, std::size_t>> targets;
    targets.reserve(mappings_.size());
    for (const auto& m : mappings_) targets.emplace_back(m.path, m.length);

    prewarm_stop_.store(false, std::memory_order_relaxed);
    prewarm_thread_ = std::thread([this, targets = std::move(targets)] {
        constexpr std::size_t kBufBytes = 4ULL << 20;  // 4 MiB sequential chunks
        std::vector<std::uint8_t> buf(kBufBytes);
        for (const auto& [path, len] : targets) {
            if (prewarm_stop_.load(std::memory_order_relaxed)) return;
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            ::posix_fadvise(fd, 0, static_cast<off_t>(len), POSIX_FADV_SEQUENTIAL);
            std::size_t off = 0;
            while (off < len && !prewarm_stop_.load(std::memory_order_relaxed)) {
                const std::size_t want = std::min(kBufBytes, len - off);
                const ssize_t n        = ::pread(fd, buf.data(), want, static_cast<off_t>(off));
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    break;
                }
                off += static_cast<std::size_t>(n);
            }
            ::close(fd);
        }
    });
}

void PleStore::stop_prewarm() {
    prewarm_stop_.store(true, std::memory_order_relaxed);
    if (prewarm_thread_.joinable()) prewarm_thread_.join();
}

void PleStore::ensure_gather_pool() {
    if (!workers_.empty()) return;
    const unsigned hw       = std::thread::hardware_concurrency();
    const std::size_t total_threads = std::clamp<std::size_t>(hw ? hw : 8U, 4U, 16U);
    const std::size_t count = total_threads - 1U;  // caller executes slice 0
    pool_stop_              = false;
    workers_.reserve(count);
    for (std::size_t w = 0; w < count; ++w) {
        workers_.emplace_back([this, w, total_threads] {
            std::uint64_t seen = 0;
            for (;;) {
                const std::int32_t* tokens = nullptr;
                int T                      = 0;
                NgramHistory hist{};
                std::uint8_t* staging = nullptr;
                {
                    std::unique_lock lock(pool_mu_);
                    pool_cv_.wait(lock, [&] { return pool_stop_ || job_gen_ != seen; });
                    if (pool_stop_) return;
                    seen    = job_gen_;
                    tokens  = job_tokens_;
                    T       = job_T_;
                    hist    = job_history_;
                    staging = job_staging_;
                }
                const int slice_id = static_cast<int>(w + 1U);
                const int t_begin  = static_cast<int>((std::size_t(T) * std::size_t(slice_id)) /
                                                      total_threads);
                const int t_end    = static_cast<int>((std::size_t(T) * std::size_t(slice_id + 1)) /
                                                      total_threads);
                if (t_begin < t_end) {
                    gather_tokens_slice(tokens, t_begin, t_end, hist, staging);
                }
                {
                    std::lock_guard lock(pool_mu_);
                    if (--workers_pending_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
}

void PleStore::stop_gather_pool() {
    if (workers_.empty()) return;
    {
        std::lock_guard lock(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
}

void PleStore::gather_tokens_slice(const std::int32_t* tokens, int t_begin, int t_end,
                                   const NgramHistory& history,
                                   std::uint8_t* staging) const noexcept {
    if (t_begin >= t_end) return;
    std::int32_t prev1;
    std::int32_t prev2;
    if (t_begin == 0) {
        prev1 = history.prev1;
        prev2 = history.prev2;
    } else if (t_begin == 1) {
        prev1 = tokens[0];
        prev2 = history.prev1;
    } else {
        prev1 = tokens[t_begin - 1];
        prev2 = tokens[t_begin - 2];
    }

    const std::int64_t m0 = params_.multipliers[0];
    const std::int64_t m1 = params_.multipliers[1];
    const std::int64_t m2 = params_.multipliers[2];
    const std::int32_t eos = params_.eos;
    const FastDivU64 sdiv  = shard_div_;
    const auto* bases      = shard_base_.data();

    auto fast_rem_signed = [](std::int64_t v, const FastDivU64& fd) noexcept -> std::int64_t {
        if (fd.d <= 1) return 0;
        const bool neg = v < 0;
        const std::uint64_t av = neg ? (0ULL - static_cast<std::uint64_t>(v))
                                     : static_cast<std::uint64_t>(v);
        const std::uint64_t q =
            static_cast<std::uint64_t>((static_cast<unsigned __int128>(av) * fd.inv) >> 64);
        std::uint64_t r = av - q * fd.d;
        if (r >= fd.d) r -= fd.d;
        return neg ? -static_cast<std::int64_t>(r) : static_cast<std::int64_t>(r);
    };

    auto row_to_ptr = [&](std::uint64_t row) noexcept -> const std::uint8_t* {
        std::uint64_t shard = 0;
        std::uint64_t local = row;
        if (sdiv.d >= 2) {
            shard = static_cast<std::uint64_t>(
                (static_cast<unsigned __int128>(row) * sdiv.inv) >> 64);
            local = row - shard * sdiv.d;
            if (local >= sdiv.d) {
                local -= sdiv.d;
                ++shard;
            }
        }
        return bases[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
    };

    auto fill_token_ptrs = [&](int t, const std::uint8_t* dst_ptrs[kNgramHeads]) noexcept {
        const std::int32_t x0     = tokens[t];
        const std::int32_t h1     = prev1;
        const std::int32_t h2     = (prev1 == eos) ? eos : prev2;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            const auto row = static_cast<std::uint64_t>(
                fast_rem_signed(mixed2, head_div_[h]) + params_.head_offsets[h]);
            const std::uint8_t* p = row_to_ptr(row);
            dst_ptrs[h]           = p;
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 64, 0, 0);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            const auto row = static_cast<std::uint64_t>(
                fast_rem_signed(mixed3, head_div_[h]) + params_.head_offsets[h]);
            const std::uint8_t* p = row_to_ptr(row);
            dst_ptrs[h]           = p;
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 64, 0, 0);
        }
        prev2 = prev1;
        prev1 = x0;
    };

    // Double-buffered 1-token-ahead pointer queue (16 rows = 32 cache lines prefetched ahead).
    const std::uint8_t* ptrs[2][kNgramHeads];
    fill_token_ptrs(t_begin, ptrs[0]);
    for (int t = t_begin; t < t_end; ++t) {
        const int cur = (t - t_begin) & 1;
        if (t + 1 < t_end) {
            fill_token_ptrs(t + 1, ptrs[cur ^ 1]);
        }
        std::uint8_t* out = staging + static_cast<std::size_t>(t) * kNgramHeads * kNgramRowBytes;
        for (int h = 0; h < kNgramHeads; ++h) {
            std::memcpy(out + static_cast<std::size_t>(h) * kNgramRowBytes, ptrs[cur][h],
                        kNgramRowBytes);
        }
    }
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kParallelMinT = 64;
    const std::size_t n         = static_cast<std::size_t>(T) * kNgramHeads;
    if (T >= kParallelMinT) {
        ensure_gather_pool();
        const std::size_t total_threads = workers_.size() + 1U;
        {
            std::lock_guard lock(pool_mu_);
            job_tokens_      = tokens;
            job_T_           = T;
            job_history_     = history;
            job_staging_     = staging;
            workers_pending_ = workers_.size();
            ++job_gen_;
        }
        pool_cv_.notify_all();
        // Calling thread executes slice 0 concurrently with worker pool.
        const int t_end0 = static_cast<int>(std::size_t(T) / total_threads);
        if (t_end0 > 0) {
            gather_tokens_slice(tokens, 0, t_end0, history, staging);
        }
        std::unique_lock lock(pool_mu_);
        pool_done_cv_.wait(lock, [&] { return workers_pending_ == 0; });
    } else {
        gather_tokens_slice(tokens, 0, T, history, staging);
    }
    lookups_ += n;
}

void PleStore::gather_tree_tokens(const std::int32_t* tokens, const std::int32_t* parent, int T,
                                  const NgramHistory& history, std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT = 32;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids  = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_tree_row_ids(params_, tokens, parent, T, history, ids);
    const std::uint64_t sr = params_.shard_rows;
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row   = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * kNgramRowBytes, stack_ptrs[i], kNgramRowBytes);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row   = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            std::memcpy(staging + i * kNgramRowBytes, src, kNgramRowBytes);
        }
    }
    lookups_ += n;
}

}  // namespace qwengine::io
