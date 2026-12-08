#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int32_t round_capacity(int32_t tokens) {
    if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
    const int32_t page = kernels::kQsaKvPageTokens;
    if (tokens > std::numeric_limits<int32_t>::max() - (page - 1)) {
        throw std::invalid_argument("max_context exceeds the page-aligned position range");
    }
    return (tokens + page - 1) / page * page;
}

struct Layout {
    int32_t capacity          = 0;
    int32_t max_pages_per_seq = 0;
    int32_t kv_pages          = 0;
    int32_t kv_pool_tokens    = 0;
    int32_t kv_heads          = 2;
    int32_t max_running       = 1;
    int32_t loop_passes       = 1;
    int32_t base_qsa          = kQsaCaches;
    int32_t core_qsa_first    = 0;
    int32_t core_qsa_count    = 0;
    int32_t core_gdn_first    = 0;
    int32_t core_gdn_count    = 0;
    int32_t num_qsa           = kQsaCaches;

    std::vector<std::size_t> gdn_pools, gdn_records;
    std::size_t gdn_control       = 0;
    std::vector<std::size_t> kv, block_keys;
    std::size_t indexer_rings     = 0;
    std::size_t ple               = 0;
    std::size_t ple_history       = 0;
    std::size_t block_tables      = 0;
    std::size_t dflash_ring       = 0;
    std::size_t dflash_ring_bytes = 0;
    std::size_t dflash_tip        = 0;
    std::size_t dflash_tip_bytes  = 0;
    std::vector<std::size_t> gdn_ckpts;
    std::vector<std::size_t> gdn_ckpt_bytes;
    std::size_t ple_ckpt          = 0;
    std::size_t ple_ckpt_bytes    = 0;
    std::size_t total             = 0;

    std::size_t gdn_pool_bytes    = 0;
    std::size_t gdn_rec_bytes     = 0;
    std::size_t kv_bytes          = 0;
    std::size_t block_keys_bytes  = 0;
};

Layout build_layout(const StateOptions& o) {
    if (o.tp_size != 1 && o.tp_size != 2) {
        throw std::invalid_argument("StateOptions: tp_size must be 1 or 2");
    }
    if (o.max_running < 1 || o.max_running > 64) {
        throw std::invalid_argument("StateOptions: max_running must be in [1, 64]");
    }
    if (o.loop_passes < 1 || o.loop_passes > 8) {
        throw std::invalid_argument("StateOptions: loop_passes must be in [1, 8]");
    }
    if (o.kv_pages < 0 || o.gdn_ckpt_slots < 0 || o.dflash_tip_slots < 0) {
        throw std::invalid_argument("StateOptions: pool sizes must be non-negative");
    }

    Layout l;
    l.capacity          = round_capacity(o.max_context);
    l.max_pages_per_seq = l.capacity / kernels::kQsaKvPageTokens;
    l.kv_pages          = o.kv_pages > 0 ? o.kv_pages : l.max_pages_per_seq;
    if (l.kv_pages > std::numeric_limits<int32_t>::max() / kernels::kQsaKvPageTokens) {
        throw std::invalid_argument("StateOptions: kv_pages exceeds int32 token addressing");
    }
    l.kv_pool_tokens = l.kv_pages * kernels::kQsaKvPageTokens;
    l.kv_heads       = dims::kQsaKvHeads / o.tp_size;
    l.max_running    = o.max_running;
    l.loop_passes    = o.loop_passes;
    l.base_qsa       = o.has_mtp ? kQsaCaches : kMtpCache;
    if (l.loop_passes > 1) {
        if (o.loop_core_start <= dims::kPleLayer || o.loop_core_start >= o.loop_core_end ||
            o.loop_core_end > dims::kLayers) {
            throw std::invalid_argument("invalid loop core range in StateOptions");
        }
        int32_t first_q = -1;
        int32_t count_q = 0;
        for (int32_t lid = o.loop_core_start; lid < o.loop_core_end; ++lid) {
            if (dims::is_qsa_layer(lid)) {
                if (first_q < 0) first_q = dims::qsa_index(lid);
                ++count_q;
            }
        }
        l.core_qsa_first = first_q < 0 ? 0 : first_q;
        l.core_qsa_count = count_q;
        l.core_gdn_first = dims::gdn_index(o.loop_core_start);
        l.core_gdn_count = dims::gdn_index(o.loop_core_end) - l.core_gdn_first;
    }
    l.num_qsa = l.base_qsa + (l.loop_passes - 1) * l.core_qsa_count;
    l.gdn_pools.resize(std::size_t(l.loop_passes));
    l.gdn_records.resize(std::size_t(l.loop_passes));
    l.kv.resize(std::size_t(l.num_qsa));
    l.block_keys.resize(std::size_t(l.num_qsa));

    std::size_t off  = 0;
    l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(l.max_running, o.tp_size);
    l.gdn_rec_bytes  = kernels::gdn_records_bytes(o.tp_size, l.max_running);
    for (int32_t p = 0; p < l.loop_passes; ++p) {
        l.gdn_pools[std::size_t(p)]   = off;
        off                           = align_up(off + l.gdn_pool_bytes);
        l.gdn_records[std::size_t(p)] = off;
        off                           = align_up(off + l.gdn_rec_bytes);
    }
    l.gdn_control = off;
    off           = align_up(off + sizeof(kernels::GdnStepControl));

    // Position-major regions: KV planes + paged indexer block keys ([kv_pages * 16][128]).
    l.kv_bytes         = kernels::qsa_kv_layer_bytes(o.kv_format, l.kv_pool_tokens, l.kv_heads);
    l.block_keys_bytes = std::size_t(l.kv_pool_tokens / 4) * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);
    for (int i = 0; i < l.num_qsa; ++i) {
        l.kv[std::size_t(i)]         = off;
        off                          = align_up(off + l.kv_bytes);
        l.block_keys[std::size_t(i)] = off;
        off                          = align_up(off + l.block_keys_bytes);
    }

    // Contiguous layer-major QSA indexer rings: [num_qsa][max_running][16][128] BF16.
    l.indexer_rings = off;
    off = align_up(off + std::size_t(l.num_qsa) * std::size_t(l.max_running) *
                             dims::kIndexerRawRing * dims::kIndexerHeadDim * sizeof(__nv_bfloat16));

    // PLE conv state pool [max_running][9][8192] BF16 + device n-gram history [max_running][2] I32.
    l.ple = off;
    off   = align_up(off + std::size_t(l.max_running) * std::size_t(dims::kPleConvState) *
                               dims::kStreamHidden * sizeof(__nv_bfloat16));
    l.ple_history = off;
    off           = align_up(off + std::size_t(l.max_running) * 2u * sizeof(int32_t));

    // Per-slot physical KV block tables [max_running][max_pages_per_seq] I32.
    l.block_tables = off;
    off            = align_up(off + std::size_t(l.max_running) * std::size_t(l.max_pages_per_seq) *
                                        sizeof(int32_t));

    // DFlash2 active KV ring pools: [5 layers][K|V][max_running][2048][256] BF16.
    if (o.has_dflash) {
        const std::size_t layer_slot_bytes =
            std::size_t(l.max_running) * kernels::kDflashRingCapacity * kernels::kDflashKvDim *
            sizeof(__nv_bfloat16);
        l.dflash_ring       = off;
        l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2u * layer_slot_bytes;
        off                 = align_up(off + l.dflash_ring_bytes);

        if (o.dflash_tip_slots > 0) {
            const std::size_t tip_layer_bytes =
                std::size_t(o.dflash_tip_slots) * kernels::kDflashRingCapacity *
                kernels::kDflashKvDim * sizeof(__nv_bfloat16);
            l.dflash_tip       = off;
            l.dflash_tip_bytes = std::size_t(kernels::kDflashLayers) * 2u * tip_layer_bytes;
            off                = align_up(off + l.dflash_tip_bytes);
        }
    }

    // Device BF16 GDN + PLE/indexer checkpoint pools.
    // Pass 0 stores all 30 GDN layers; extra loop passes p >= 1 store only the core GDN layers.
    if (o.gdn_ckpt_slots > 0) {
        l.gdn_ckpts.resize(std::size_t(l.loop_passes));
        l.gdn_ckpt_bytes.resize(std::size_t(l.loop_passes));
        for (int32_t p = 0; p < l.loop_passes; ++p) {
            const int32_t nlayers = (p == 0) ? dims::kGdnLayers : l.core_gdn_count;
            l.gdn_ckpts[std::size_t(p)] = off;
            l.gdn_ckpt_bytes[std::size_t(p)] =
                nlayers > 0 ? kernels::gdn_checkpoint_pool_bytes(o.gdn_ckpt_slots, o.tp_size, nlayers)
                            : 0u;
            off = align_up(off + l.gdn_ckpt_bytes[std::size_t(p)]);
        }

        l.ple_ckpt       = off;
        l.ple_ckpt_bytes = kernels::ple_checkpoint_pool_bytes(o.gdn_ckpt_slots, l.num_qsa);
        off              = align_up(off + l.ple_ckpt_bytes);
    }

    l.total = off;
    return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) {
    return build_layout(options).total;
}

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
    const Layout l    = build_layout(options);
    const auto planes = kernels::qsa_kv_planes(options.kv_format, l.kv_pool_tokens, l.kv_heads);
    std::vector<PositionRegion> regions;
    for (int i = 0; i < l.num_qsa; ++i) {
        for (const auto& p : planes) {
            if (p.bytes) {
                regions.push_back(
                    {l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(l.kv_pool_tokens)});
            }
        }
        regions.push_back({l.block_keys[std::size_t(i)], l.block_keys_bytes,
                           l.block_keys_bytes / std::size_t(l.kv_pool_tokens)});
    }
    return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory) : options_(options) {
    const Layout l     = build_layout(options);
    capacity_          = l.capacity;
    max_pages_per_seq_ = l.max_pages_per_seq;
    kv_pages_          = l.kv_pages;
    kv_pool_tokens_    = l.kv_pool_tokens;
    max_running_       = l.max_running;
    bytes_             = l.total;
    if (memory) {
        base_ = static_cast<unsigned char*>(memory);
    } else {
        buffer_ = DeviceBuffer(l.total);
        buffer_.fill(0);
        base_ = static_cast<unsigned char*>(buffer_.p);
    }
    auto* base       = base_;
    loop_passes_     = l.loop_passes;
    base_qsa_caches_ = l.base_qsa;
    core_qsa_first_  = l.core_qsa_first;
    core_qsa_count_  = l.core_qsa_count;
    core_gdn_first_  = l.core_gdn_first;
    core_gdn_count_  = l.core_gdn_count;
    gdn_pool_bytes_  = l.gdn_pool_bytes;
    gdn_pools_.resize(std::size_t(l.loop_passes));
    gdn_records_.resize(std::size_t(l.loop_passes));
    for (int32_t p = 0; p < l.loop_passes; ++p) {
        gdn_pools_[std::size_t(p)] = kernels::gdn_state_pool_bind(
            base + l.gdn_pools[std::size_t(p)], l.gdn_pool_bytes, l.max_running, options.tp_size);
        gdn_records_[std::size_t(p)] = kernels::gdn_records_bind(
            base + l.gdn_records[std::size_t(p)], l.gdn_rec_bytes, options.tp_size, l.max_running);
    }
    gdn_control_    = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
    num_qsa_caches_ = l.num_qsa;
    indexer_rings_  = reinterpret_cast<__nv_bfloat16*>(base + l.indexer_rings);
    const std::size_t ring_layer_elems =
        std::size_t(l.max_running) * dims::kIndexerRawRing * dims::kIndexerHeadDim;
    qsa_.resize(std::size_t(l.num_qsa));
    for (int i = 0; i < l.num_qsa; ++i) {
        QsaLayerState& q = qsa_[std::size_t(i)];
        q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)],
                                          l.kv_pool_tokens, l.kv_heads);
        q.ring       = indexer_rings_ + std::size_t(i) * ring_layer_elems;
        q.block_keys = reinterpret_cast<__nv_bfloat16*>(base + l.block_keys[std::size_t(i)]);
    }

    ple_state_        = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
    ple_history_dev_  = reinterpret_cast<int32_t*>(base + l.ple_history);
    block_tables_dev_ = reinterpret_cast<int32_t*>(base + l.block_tables);

    if (options.has_dflash) {
        dflash_ring_base_       = base + l.dflash_ring;
        dflash_ring_bytes_      = l.dflash_ring_bytes;
        const std::size_t elems = std::size_t(l.max_running) * kernels::kDflashRingCapacity *
                                  kernels::kDflashKvDim;
        auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
        for (int i = 0; i < kernels::kDflashLayers; ++i) {
            dflash_k_[std::size_t(i)] = p;
            p += elems;
            dflash_v_[std::size_t(i)] = p;
            p += elems;
        }
        if (options.dflash_tip_slots > 0) {
            const std::size_t tip_elems = std::size_t(options.dflash_tip_slots) *
                                          kernels::kDflashRingCapacity * kernels::kDflashKvDim;
            auto* tp = reinterpret_cast<__nv_bfloat16*>(base + l.dflash_tip);
            for (int i = 0; i < kernels::kDflashLayers; ++i) {
                dflash_tip_k_[std::size_t(i)] = tp;
                tp += tip_elems;
                dflash_tip_v_[std::size_t(i)] = tp;
                tp += tip_elems;
            }
        }
    }

    if (options.gdn_ckpt_slots > 0) {
        gdn_ckpt_pools_.resize(std::size_t(l.loop_passes));
        for (int32_t p = 0; p < l.loop_passes; ++p) {
            const int32_t nlayers = (p == 0) ? dims::kGdnLayers : l.core_gdn_count;
            if (nlayers > 0) {
                gdn_ckpt_pools_[std::size_t(p)] = kernels::gdn_checkpoint_pool_bind(
                    base + l.gdn_ckpts[std::size_t(p)], l.gdn_ckpt_bytes[std::size_t(p)],
                    options.gdn_ckpt_slots, options.tp_size, nlayers);
            }
        }
        ple_ckpt_pool_ = kernels::ple_checkpoint_pool_bind(
            base + l.ple_ckpt, l.ple_ckpt_bytes, options.gdn_ckpt_slots, l.num_qsa);
    }
}

void ModelState::require_active_slot(int32_t active_slot, const char* what) const {
    if (active_slot < 0 || active_slot >= max_running_) {
        throw std::out_of_range(std::string(what) + ": active_slot " + std::to_string(active_slot) +
                                " out of range [0, " + std::to_string(max_running_) + ")");
    }
}

void ModelState::reset(cudaStream_t stream) {
    std::size_t at = 0;
    for (const PositionRegion& r : position_regions(options_)) {
        if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
        at = std::max(at, r.offset + r.bytes);
    }
    if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void ModelState::save_checkpoint(int32_t active_slot, int32_t ckpt_slot, cudaStream_t stream,
                                 int32_t active_loop_passes) {
    require_active_slot(active_slot, "save_checkpoint");
    if (gdn_ckpt_pools_.empty() || gdn_ckpt_pools_[0].num_slots <= 0 || ckpt_slot < 0 ||
        ckpt_slot >= gdn_ckpt_pools_[0].num_slots) {
        throw std::out_of_range("save_checkpoint: ckpt_slot out of range");
    }
    const int32_t passes =
        (active_loop_passes > 0) ? std::min(active_loop_passes, loop_passes_) : loop_passes_;
    kernels::gdn_checkpoint_save_bf16(gdn_pools_[0], active_slot, gdn_ckpt_pools_[0], ckpt_slot,
                                      stream, 0);
    for (int32_t p = 1; p < passes; ++p) {
        if (gdn_ckpt_pools_[std::size_t(p)].num_slots > 0) {
            kernels::gdn_checkpoint_save_bf16(gdn_pools_[std::size_t(p)], active_slot,
                                              gdn_ckpt_pools_[std::size_t(p)], ckpt_slot, stream,
                                              core_gdn_first_);
        }
    }
    kernels::ple_checkpoint_save(ple_state_, indexer_rings_, active_slot, ple_ckpt_pool_, ckpt_slot,
                                 stream, max_running_);
}

void ModelState::restore_checkpoint(int32_t ckpt_slot, int32_t active_slot, cudaStream_t stream,
                                    int32_t active_loop_passes) {
    require_active_slot(active_slot, "restore_checkpoint");
    if (gdn_ckpt_pools_.empty() || gdn_ckpt_pools_[0].num_slots <= 0 || ckpt_slot < 0 ||
        ckpt_slot >= gdn_ckpt_pools_[0].num_slots) {
        throw std::out_of_range("restore_checkpoint: ckpt_slot out of range");
    }
    const int32_t passes =
        (active_loop_passes > 0) ? std::min(active_loop_passes, loop_passes_) : loop_passes_;
    kernels::gdn_checkpoint_restore_bf16(gdn_ckpt_pools_[0], ckpt_slot, gdn_pools_[0], active_slot,
                                         stream, 0);
    for (int32_t p = 1; p < passes; ++p) {
        if (gdn_ckpt_pools_[std::size_t(p)].num_slots > 0) {
            kernels::gdn_checkpoint_restore_bf16(gdn_ckpt_pools_[std::size_t(p)], ckpt_slot,
                                                 gdn_pools_[std::size_t(p)], active_slot, stream,
                                                 core_gdn_first_);
        }
    }
    kernels::ple_checkpoint_restore(ple_ckpt_pool_, ckpt_slot, ple_state_, indexer_rings_,
                                    active_slot, stream, max_running_);
}

void ModelState::save_dflash_tip(int32_t active_slot, int32_t tip_slot, cudaStream_t stream) {
    require_active_slot(active_slot, "save_dflash_tip");
    if (!options_.has_dflash || tip_slot < 0 || tip_slot >= options_.dflash_tip_slots) {
        throw std::out_of_range("save_dflash_tip: tip_slot out of range");
    }
    const std::size_t ring_elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    const std::size_t ring_bytes = ring_elems * sizeof(__nv_bfloat16);
    for (int32_t l = 0; l < kernels::kDflashLayers; ++l) {
        CUDA_CHECK(cudaMemcpyAsync(dflash_tip_k_[std::size_t(l)] + std::size_t(tip_slot) * ring_elems,
                                   dflash_k_ring(l, active_slot), ring_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dflash_tip_v_[std::size_t(l)] + std::size_t(tip_slot) * ring_elems,
                                   dflash_v_ring(l, active_slot), ring_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

void ModelState::restore_dflash_tip(int32_t tip_slot, int32_t active_slot, cudaStream_t stream) {
    require_active_slot(active_slot, "restore_dflash_tip");
    if (!options_.has_dflash || tip_slot < 0 || tip_slot >= options_.dflash_tip_slots) {
        throw std::out_of_range("restore_dflash_tip: tip_slot out of range");
    }
    const std::size_t ring_elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    const std::size_t ring_bytes = ring_elems * sizeof(__nv_bfloat16);
    for (int32_t l = 0; l < kernels::kDflashLayers; ++l) {
        CUDA_CHECK(cudaMemcpyAsync(dflash_k_ring(l, active_slot),
                                   dflash_tip_k_[std::size_t(l)] + std::size_t(tip_slot) * ring_elems,
                                   ring_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(dflash_v_ring(l, active_slot),
                                   dflash_tip_v_[std::size_t(l)] + std::size_t(tip_slot) * ring_elems,
                                   ring_bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void ModelState::clear_active_slot(int32_t active_slot, cudaStream_t stream, bool skip_gdn,
                                   bool skip_dflash, bool skip_ple) {
    require_active_slot(active_slot, "clear_active_slot");
    if (!skip_gdn) {
        const std::size_t rec_bytes  = kernels::gdn_state_slot_recurrent_bytes(options_.tp_size);
        const std::size_t conv_bytes = kernels::gdn_state_slot_conv_bytes(options_.tp_size);
        for (int32_t p = 0; p < loop_passes_; ++p) {
            CUDA_CHECK(cudaMemsetAsync(gdn_recurrent(0, p, active_slot), 0, rec_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(gdn_conv(0, p, active_slot), 0, conv_bytes, stream));
        }
    }
    if (!skip_ple) {
        const std::size_t ple_bytes =
            std::size_t(dims::kPleConvState) * dims::kStreamHidden * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemsetAsync(ple_conv_state(active_slot), 0, ple_bytes, stream));
    }
    if (!skip_gdn && !skip_dflash && !skip_ple) {
        const std::size_t ring_bytes =
            std::size_t(dims::kIndexerRawRing) * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);
        for (int32_t c = 0; c < num_qsa_caches_; ++c) {
            CUDA_CHECK(cudaMemsetAsync(indexer_ring_slot(c, active_slot), 0, ring_bytes, stream));
        }
    }
    if (options_.has_dflash && !skip_dflash) {
        const std::size_t df_bytes =
            std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
        for (int32_t l = 0; l < kernels::kDflashLayers; ++l) {
            CUDA_CHECK(cudaMemsetAsync(dflash_k_ring(l, active_slot), 0, df_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(dflash_v_ring(l, active_slot), 0, df_bytes, stream));
        }
    }
}

void ModelState::upload_block_table(int32_t active_slot, std::span<const int32_t> pages,
                                    int32_t start_logical_page, cudaStream_t stream) {
    require_active_slot(active_slot, "upload_block_table");
    if (pages.empty()) return;
    if (start_logical_page < 0 ||
        start_logical_page + static_cast<int32_t>(pages.size()) > max_pages_per_seq_) {
        throw std::out_of_range("upload_block_table: logical page range exceeds max_pages_per_seq");
    }
    int32_t* dst = block_table_slot(active_slot) + start_logical_page;
    CUDA_CHECK(cudaMemcpyAsync(dst, pages.data(), pages.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer, int32_t pass, int32_t active_slot) const {
    return kernels::gdn_recurrent_state(gdn_pools_.at(std::size_t(pass)), active_slot, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer, int32_t pass, int32_t active_slot) const {
    return kernels::gdn_conv_state(gdn_pools_.at(std::size_t(pass)), active_slot, gdn_layer);
}

int32_t ModelState::qsa_cache_index(int32_t layer, int32_t pass) const {
    const int32_t qidx = dims::qsa_index(layer);
    if (pass == 0) return qidx;
    if (pass < 0 || pass >= loop_passes_ || layer < options_.loop_core_start ||
        layer >= options_.loop_core_end || !dims::is_qsa_layer(layer)) {
        throw std::out_of_range("qsa_cache_index: invalid layer/pass");
    }
    return base_qsa_caches_ + (pass - 1) * core_qsa_count_ + (qidx - core_qsa_first_);
}

__nv_bfloat16* ModelState::indexer_ring_slot(int32_t cache, int32_t active_slot) const {
    require_active_slot(active_slot, "indexer_ring_slot");
    return qsa_.at(std::size_t(cache)).ring +
           std::size_t(active_slot) * dims::kIndexerRawRing * dims::kIndexerHeadDim;
}

int32_t* ModelState::block_table_slot(int32_t active_slot) const {
    require_active_slot(active_slot, "block_table_slot");
    return block_tables_dev_ + std::size_t(active_slot) * std::size_t(max_pages_per_seq_);
}

__nv_bfloat16* ModelState::ple_conv_state(int32_t active_slot) const {
    require_active_slot(active_slot, "ple_conv_state");
    return ple_state_ +
           std::size_t(active_slot) * std::size_t(dims::kPleConvState) * dims::kStreamHidden;
}

int32_t* ModelState::ple_history_slot(int32_t active_slot) const {
    require_active_slot(active_slot, "ple_history_slot");
    return ple_history_dev_ + std::size_t(active_slot) * 2u;
}

__nv_bfloat16* ModelState::dflash_k_ring(int32_t layer, int32_t active_slot) const {
    require_active_slot(active_slot, "dflash_k_ring");
    return dflash_k_.at(std::size_t(layer)) +
           std::size_t(active_slot) * kernels::kDflashRingCapacity * kernels::kDflashKvDim;
}

__nv_bfloat16* ModelState::dflash_v_ring(int32_t layer, int32_t active_slot) const {
    require_active_slot(active_slot, "dflash_v_ring");
    return dflash_v_.at(std::size_t(layer)) +
           std::size_t(active_slot) * kernels::kDflashRingCapacity * kernels::kDflashKvDim;
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
    std::vector<Region> r;
    r.reserve(std::size_t(2 * loop_passes_ + 1 + num_qsa_caches_ + (options_.has_dflash ? 10 : 0)));
    for (int32_t p = 0; p < loop_passes_; ++p) {
        r.push_back({gdn_recurrent(0, p, 0), kernels::gdn_state_slot_recurrent_bytes(options_.tp_size)});
        r.push_back({gdn_conv(0, p, 0), kernels::gdn_state_slot_conv_bytes(options_.tp_size)});
    }
    r.push_back({ple_conv_state(0),
                 std::size_t(dims::kPleConvState) * dims::kStreamHidden * sizeof(__nv_bfloat16)});
    for (int i = 0; i < num_qsa_caches_; ++i) {
        r.push_back({indexer_ring_slot(i, 0),
                     std::size_t(dims::kIndexerRawRing) * dims::kIndexerHeadDim * sizeof(__nv_bfloat16)});
    }
    if (options_.has_dflash && dflash_ring_bytes_ > 0) {
        const std::size_t ring_bytes =
            std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
        for (int i = 0; i < kernels::kDflashLayers; ++i) {
            r.push_back({dflash_k_ring(i, 0), ring_bytes});
            r.push_back({dflash_v_ring(i, 0), ring_bytes});
        }
    }
    return r;
}

}  // namespace qwengine::model
