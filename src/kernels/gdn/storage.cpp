// Modified for qwengine from cinference:src/core/linear_attention_state.cpp and
// cinference:src/core/gdn_replay_records.cpp @ 383e5db. See NOTICE.
//
// qwengine keeps one fixed geometry (36 layers, 48 value heads, 10240 conv channels, record width
// 16, a single sequence), so the pool and record planners reduce to fixed region lists.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using namespace gdn_dims;

constexpr std::size_t kAlign = 256;

void require_tp_size(std::int32_t tp_size) {
    if (tp_size != 1 && tp_size != 2) {
        throw std::invalid_argument("GDN storage: tp_size must be 1 or 2");
    }
}

struct PoolLayout {
    gdn::LayoutRegion recurrent;
    gdn::LayoutRegion conv;
    std::size_t total = 0;
};

PoolLayout plan_pool(std::int32_t slots, std::int32_t tp_size) {
    require_tp_size(tp_size);
    if (slots <= 0) { throw std::invalid_argument("GDN state pool: slot count must be positive"); }
    gdn::LayoutBuilder builder;
    PoolLayout layout;
    layout.recurrent =
        builder.add(static_cast<std::size_t>(slots) * gdn_state_slot_recurrent_bytes(tp_size),
                    kAlign, "GDN recurrent state");
    layout.conv = builder.add(static_cast<std::size_t>(slots) * gdn_state_slot_conv_bytes(tp_size),
                              kAlign, "GDN conv state");
    layout.total = builder.finish(kAlign, "GDN state pool");
    return layout;
}

void require_layer_count(std::int32_t num_layers) {
    if (num_layers <= 0 || num_layers > kLayers) {
        throw std::invalid_argument("GDN checkpoint: num_layers must be in [1, kLayers]");
    }
}

PoolLayout plan_checkpoint_pool(std::int32_t num_slots, std::int32_t tp_size,
                                std::int32_t num_layers) {
    require_tp_size(tp_size);
    require_layer_count(num_layers);
    if (num_slots <= 0) {
        throw std::invalid_argument("GDN checkpoint pool: slot count must be positive");
    }
    gdn::LayoutBuilder builder;
    PoolLayout layout;
    layout.recurrent = builder.add(
        static_cast<std::size_t>(num_slots) *
            gdn_checkpoint_slot_recurrent_bytes(tp_size, num_layers),
        kAlign, "GDN checkpoint recurrent BF16");
    layout.conv = builder.add(
        static_cast<std::size_t>(num_slots) * gdn_checkpoint_slot_conv_bytes(tp_size, num_layers),
        kAlign, "GDN checkpoint conv BF16");
    layout.total = builder.finish(kAlign, "GDN checkpoint pool");
    return layout;
}

struct RecordLayout {
    gdn::LayoutRegion conv;
    gdn::LayoutRegion key;
    gdn::LayoutRegion value;
    gdn::LayoutRegion gate;
    std::size_t total = 0;
};

RecordLayout plan_records(std::int32_t tp_size, std::int32_t batch_size) {
    require_tp_size(tp_size);
    if (batch_size <= 0) {
        throw std::invalid_argument("GDN records: batch_size must be positive");
    }
    const std::size_t columns =
        static_cast<std::size_t>(batch_size) * kLayers * kMaxRecordWidth;
    gdn::LayoutBuilder builder;
    RecordLayout layout;
    layout.conv = builder.add(columns * static_cast<std::size_t>(conv_channels(tp_size)) *
                                  sizeof(__nv_bfloat16),
                              kAlign, "GDN conv records");
    layout.key = builder.add(columns * static_cast<std::size_t>(key_dim(tp_size)) *
                                 sizeof(__nv_bfloat16),
                             kAlign, "GDN key records");
    layout.value = builder.add(columns * static_cast<std::size_t>(value_dim(tp_size)) *
                                   sizeof(__nv_bfloat16),
                               kAlign, "GDN value records");
    layout.gate = builder.add(columns * static_cast<std::size_t>(value_heads(tp_size)) * 2 *
                                  sizeof(float),
                              kAlign, "GDN gate records");
    layout.total = builder.finish(kAlign, "GDN records");
    return layout;
}

void require_slot_layer(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer) {
    require_tp_size(pool.tp_size);
    if (slot < 0 || slot >= pool.slots) { throw std::out_of_range("GDN state slot out of range"); }
    if (layer < 0 || layer >= kLayers) { throw std::out_of_range("GDN layer out of range"); }
}

} // namespace

std::size_t gdn_state_slot_recurrent_bytes(std::int32_t tp_size) {
    require_tp_size(tp_size);
    return static_cast<std::size_t>(kLayers) * recurrent_layer_elems(tp_size) * sizeof(float);
}

std::size_t gdn_state_slot_conv_bytes(std::int32_t tp_size) {
    require_tp_size(tp_size);
    return static_cast<std::size_t>(kLayers) * conv_layer_elems(tp_size) * sizeof(__nv_bfloat16);
}

std::size_t gdn_state_pool_bytes(std::int32_t slots, std::int32_t tp_size) {
    return plan_pool(slots, tp_size).total;
}

GdnStatePool gdn_state_pool_bind(void* backing, std::size_t backing_bytes, std::int32_t slots,
                                 std::int32_t tp_size) {
    const PoolLayout layout = plan_pool(slots, tp_size);
    GdnStatePool pool;
    pool.recurrent = static_cast<float*>(layout.recurrent.bind(backing, backing_bytes));
    pool.conv      = static_cast<__nv_bfloat16*>(layout.conv.bind(backing, backing_bytes));
    pool.slots     = slots;
    pool.tp_size   = tp_size;
    return pool;
}

float* gdn_recurrent_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer) {
    require_slot_layer(pool, slot, layer);
    return pool.recurrent +
           (static_cast<std::size_t>(slot) * kLayers + static_cast<std::size_t>(layer)) *
               recurrent_layer_elems(pool.tp_size);
}

__nv_bfloat16* gdn_conv_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer) {
    require_slot_layer(pool, slot, layer);
    return pool.conv +
           (static_cast<std::size_t>(slot) * kLayers + static_cast<std::size_t>(layer)) *
               conv_layer_elems(pool.tp_size);
}

std::size_t gdn_checkpoint_slot_recurrent_bytes(std::int32_t tp_size, std::int32_t num_layers) {
    require_tp_size(tp_size);
    require_layer_count(num_layers);
    return static_cast<std::size_t>(num_layers) * recurrent_layer_elems(tp_size) *
           sizeof(__nv_bfloat16);
}

std::size_t gdn_checkpoint_slot_conv_bytes(std::int32_t tp_size, std::int32_t num_layers) {
    require_tp_size(tp_size);
    require_layer_count(num_layers);
    return static_cast<std::size_t>(num_layers) * conv_layer_elems(tp_size) * sizeof(__nv_bfloat16);
}

std::size_t gdn_checkpoint_pool_bytes(std::int32_t num_slots, std::int32_t tp_size,
                                      std::int32_t num_layers) {
    return plan_checkpoint_pool(num_slots, tp_size, num_layers).total;
}

GdnCheckpointPool gdn_checkpoint_pool_bind(void* backing, std::size_t backing_bytes,
                                           std::int32_t num_slots, std::int32_t tp_size,
                                           std::int32_t num_layers) {
    const PoolLayout layout = plan_checkpoint_pool(num_slots, tp_size, num_layers);
    GdnCheckpointPool pool;
    pool.recurrent_bf16 = static_cast<__nv_bfloat16*>(layout.recurrent.bind(backing, backing_bytes));
    pool.conv_bf16      = static_cast<__nv_bfloat16*>(layout.conv.bind(backing, backing_bytes));
    pool.num_slots      = num_slots;
    pool.v_heads        = value_heads(tp_size);
    pool.conv_channels  = conv_channels(tp_size);
    pool.num_layers     = num_layers;
    return pool;
}

std::size_t gdn_records_bytes(std::int32_t tp_size, std::int32_t batch_size) {
    return plan_records(tp_size, batch_size).total;
}

GdnRecords gdn_records_bind(void* backing, std::size_t backing_bytes, std::int32_t tp_size,
                            std::int32_t batch_size) {
    const RecordLayout layout = plan_records(tp_size, batch_size);
    GdnRecords records;
    records.conv       = static_cast<__nv_bfloat16*>(layout.conv.bind(backing, backing_bytes));
    records.key        = static_cast<__nv_bfloat16*>(layout.key.bind(backing, backing_bytes));
    records.value      = static_cast<__nv_bfloat16*>(layout.value.bind(backing, backing_bytes));
    records.gate       = static_cast<float*>(layout.gate.bind(backing, backing_bytes));
    records.tp_size    = tp_size;
    records.batch_size = batch_size;
    return records;
}

} // namespace qwengine::kernels
