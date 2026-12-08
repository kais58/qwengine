#pragma once

// Gated DeltaNet (GDN) kernels for the 36 linear-attention layers of Qwen3.8-Flash-Next.
//
// Per-layer data flow (T = tokens in the step/chunk, all buffers token-major):
//   qkvz  BF16 [T][16384] = q(2048) | k(2048) | v(6144) | z(6144)        (Linear agent output)
//   ab    FP32 [T][96]    = a(48) | b(48)                                (BF16 GEMV output)
//   conv:     conv_out BF16 [T][10240] = silu(causal depthwise conv4(qkvz[:, 0:10240]))
//             weight F32 [10240][4] channel-major, tap 3 multiplies x[t]; history BF16 [3][10240]
//             oldest first.
//   gating:   g[t][h] = -exp(A_log[h]) * softplus(a[t][h] + dt_bias[h]), beta[t][h] = sigmoid(b)
//             (FP32 [T][48] each).
//   core:     q = conv_out[:, 0:2048], k = conv_out[:, 2048:4096], v = conv_out[:, 4096:10240]
//             are read in place (row stride 10240, no copies); q/k are L2-normalized
//             (x * rsqrt(sum x^2 + 1e-6)) per 128-wide head, value head h uses q/k head h/3,
//             S = S*exp(g); delta = beta*(v - S k); S += delta k^T; o = (S q) / sqrt(128).
//             Output core BF16 [T][6144]; state FP32 [48][128 v][128 k] per layer.
//   out_norm: out[t][h*128+d] = bf16(bf16(core*rsqrt(mean_h(core^2)+1e-6)) * w[d] * sigmoid(z)).
//
// Decode paths (CUDA-graph capturable; kernels never allocate or synchronize):
//   * plain T=1 step:   gdn_conv_decode + gdn_recurrent_decode update the state of
//                       control->source_slot in place.
//   * verify step T<=16: gdn_conv_record + gdn_recurrent_record leave every state untouched and
//                       write per-column records; after acceptance, gdn_fold (one launch, all 36
//                       layers) replays control->commit records from control->source_slot into
//                       control->destination_slot. Records + fold are bit-identical to `commit`
//                       sequential plain T=1 steps (state, conv history and outputs).
//   * gdn_swap_slots flips source/destination for ping-pong state slots (optional; the fold is
//     also correct with source == destination).
// Capture-time constants: tensor pointers, `layer`, `tokens` (the graph width) and the pool
// geometry. Dynamic per-replay values are read from the device-resident GdnStepControl
// (source/destination slot, commit count).
//
// Prefill paths (eager; host scalars are read at launch): gdn_conv_prefill and gdn_prefill
// (chunked for the leading T - T%64 tokens, chunk 64, then a recurrent tail; any T >= 1).

#include "kernels/common/spec_tree.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

namespace gdn_dims {
inline constexpr std::int32_t kLayers         = 30;
inline constexpr std::int32_t kQkHeads        = 16;
inline constexpr std::int32_t kValueHeads     = 32;
inline constexpr std::int32_t kHeadDim        = 128;
inline constexpr std::int32_t kKeyDim         = kQkHeads * kHeadDim;               // 2048
inline constexpr std::int32_t kValueDim       = kValueHeads * kHeadDim;            // 4096
inline constexpr std::int32_t kConvChannels   = 2 * kKeyDim + kValueDim;           // 8192
inline constexpr std::int32_t kConvHistory    = 3;                                 // width 4 - 1
inline constexpr std::int32_t kQkvzLd         = kConvChannels + kValueDim;         // 12288
inline constexpr std::int32_t kZOffset        = kConvChannels;                     // z columns
inline constexpr std::int32_t kAbLd           = 2 * kValueHeads;                   // 64
inline constexpr std::int32_t kMaxRecordWidth = 16;                                // verify width
inline constexpr std::int32_t kChunk          = 64;
inline constexpr std::size_t kRecurrentLayerElems =
    static_cast<std::size_t>(kValueHeads) * kHeadDim * kHeadDim;                   // 524288
inline constexpr std::size_t kConvLayerElems =
    static_cast<std::size_t>(kConvHistory) * kConvChannels;                        // 24576

inline constexpr std::int32_t qk_heads(std::int32_t tp_size) { return kQkHeads / tp_size; }
inline constexpr std::int32_t value_heads(std::int32_t tp_size) { return kValueHeads / tp_size; }
inline constexpr std::int32_t key_dim(std::int32_t tp_size) { return kKeyDim / tp_size; }
inline constexpr std::int32_t value_dim(std::int32_t tp_size) { return kValueDim / tp_size; }
inline constexpr std::int32_t conv_channels(std::int32_t tp_size) {
    return kConvChannels / tp_size;
}
inline constexpr std::int32_t qkvz_ld(std::int32_t tp_size) { return kQkvzLd / tp_size; }
inline constexpr std::int32_t ab_ld(std::int32_t tp_size) { return kAbLd / tp_size; }
inline constexpr std::size_t recurrent_layer_elems(std::int32_t tp_size) {
    return kRecurrentLayerElems / static_cast<std::size_t>(tp_size);
}
inline constexpr std::size_t conv_layer_elems(std::int32_t tp_size) {
    return kConvLayerElems / static_cast<std::size_t>(tp_size);
}
} // namespace gdn_dims

// ---------------------------------------------------------------------------------------------
// State pool: `slots` complete GDN state images (all 30 layers). Slot-major so one slot is two
// contiguous ranges (session snapshots copy a slot with two memcpys):
//   recurrent FP32 [slots][30][v_heads][128 v][128 k]   (tp=1: 60 MiB/slot, tp=2: 30 MiB/slot)
//   conv      BF16 [slots][30][3][conv_channels]        (tp=1: 1.41 MiB/slot, tp=2: 0.70 MiB/slot)
struct GdnStatePool {
    float* recurrent         = nullptr;
    __nv_bfloat16* conv      = nullptr;
    std::int32_t slots       = 0;
    std::int32_t tp_size     = 1;
};

// Total backing bytes for a pool of `slots` (>= 1) slots; regions are 256-byte aligned.
std::size_t gdn_state_pool_bytes(std::int32_t slots, std::int32_t tp_size = 1);
// Bytes of one slot's recurrent / conv image (all 30 layers).
std::size_t gdn_state_slot_recurrent_bytes(std::int32_t tp_size = 1);
std::size_t gdn_state_slot_conv_bytes(std::int32_t tp_size = 1);
// Binds caller-owned device memory (>= gdn_state_pool_bytes(slots, tp_size), 256-byte aligned).
GdnStatePool gdn_state_pool_bind(void* backing, std::size_t backing_bytes, std::int32_t slots,
                                 std::int32_t tp_size = 1);
// Per-(slot, layer) pointers; layer is the dense GDN index 0..29.
float* gdn_recurrent_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer);
__nv_bfloat16* gdn_conv_state(const GdnStatePool& pool, std::int32_t slot, std::int32_t layer);

// ---------------------------------------------------------------------------------------------
// BF16 Radix Checkpoint Pool (all 30 layers for pass 0, or `num_layers` core layers for loop passes):
//   recurrent_bf16 BF16 [num_slots][num_layers][v_heads][128][128]  (tp=2, 30L: 15.00 MiB/slot/rank)
//   conv_bf16      BF16 [num_slots][num_layers][3][conv_channels]   (tp=2, 30L:  0.70 MiB/slot/rank)
struct GdnCheckpointPool {
    __nv_bfloat16* recurrent_bf16 = nullptr;
    __nv_bfloat16* conv_bf16      = nullptr;
    std::int32_t num_slots        = 0;
    std::int32_t v_heads          = gdn_dims::kValueHeads;
    std::int32_t conv_channels    = gdn_dims::kConvChannels;
    std::int32_t num_layers       = gdn_dims::kLayers;
};

std::size_t gdn_checkpoint_slot_recurrent_bytes(std::int32_t tp_size = 1,
                                                std::int32_t num_layers = gdn_dims::kLayers);
std::size_t gdn_checkpoint_slot_conv_bytes(std::int32_t tp_size = 1,
                                           std::int32_t num_layers = gdn_dims::kLayers);
std::size_t gdn_checkpoint_pool_bytes(std::int32_t num_slots, std::int32_t tp_size = 1,
                                      std::int32_t num_layers = gdn_dims::kLayers);
GdnCheckpointPool gdn_checkpoint_pool_bind(void* backing, std::size_t backing_bytes,
                                           std::int32_t num_slots, std::int32_t tp_size = 1,
                                           std::int32_t num_layers = gdn_dims::kLayers);

// Single vectorized GPU kernel converting `ckpt_pool.num_layers` layers starting at `layer_begin`
// between FP32 recurrent <-> BF16 + copying conv.
void gdn_checkpoint_save_bf16(const GdnStatePool& active_pool, std::int32_t active_slot,
                              const GdnCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                              cudaStream_t stream, std::int32_t layer_begin = 0);
void gdn_checkpoint_restore_bf16(const GdnCheckpointPool& ckpt_pool, std::int32_t ckpt_slot,
                                 const GdnStatePool& active_pool, std::int32_t active_slot,
                                 cudaStream_t stream, std::int32_t layer_begin = 0);

// Device-resident per-step control, read by decode kernels at graph replay.
struct alignas(16) GdnStepControl {
    std::int32_t source_slot;       // committed state at the start of the step
    std::int32_t destination_slot;  // fold output (may equal source_slot)
    std::int32_t commit;            // columns the fold commits (clamped to [0, record width])
    std::int32_t reserved;
};

// ---------------------------------------------------------------------------------------------
// Verify records for all 30 layers, width capacity 16 (column index = (b * 30 + layer) * 16 + t):
//   conv  BF16 [batch_size][30][16][conv_channels]   raw conv inputs x[t]
//   key   BF16 [batch_size][30][16][qk_heads][128]   raw (unnormalized) keys
//   value BF16 [batch_size][30][16][v_heads][128]
//   gate  FP32 [batch_size][30][16][v_heads][2]      {g, beta}
struct GdnRecords {
    __nv_bfloat16* conv     = nullptr;
    __nv_bfloat16* key      = nullptr;
    __nv_bfloat16* value    = nullptr;
    float* gate             = nullptr;
    std::int32_t tp_size    = 1;
    std::int32_t batch_size = 1;
};

std::size_t gdn_records_bytes(std::int32_t tp_size = 1, std::int32_t batch_size = 1);
GdnRecords gdn_records_bind(void* backing, std::size_t backing_bytes, std::int32_t tp_size = 1,
                            std::int32_t batch_size = 1);

// ---------------------------------------------------------------------------------------------
// Convolution. `qkvz` points at row 0 of the projection output (row stride qkvz_ld(tp_size));
// only columns 0..conv_channels(tp_size)-1 are read. conv_out is BF16 [T][conv_channels].
// conv_w is F32 [conv_channels][4].

// T = 1, in place on the conv history of (control->source_slot, layer).
void gdn_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream);

// Batched T = 1 decode across B sequences (in place on pool[active_slots[b]], single launch).
void gdn_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                             const std::int32_t* active_slots, __nv_bfloat16* conv_out,
                             cudaStream_t stream);

// T = 1..16 verify columns starting from (control->source_slot, layer); no state write. Writes
// conv_out and the layer's conv record columns 0..T-1.
void gdn_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, __nv_bfloat16* conv_out, cudaStream_t stream);

// Batched T_per_seq = 1..16 verify across B sequences (reads pool[active_slots[b]], writes
// conv_out [B * T_per_seq][conv_channels] and records[b], single launch).
void gdn_conv_record_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                             std::int32_t T_per_seq, const std::int32_t* active_slots,
                             const GdnRecords& records, __nv_bfloat16* conv_out,
                             cudaStream_t stream);

// Prefill (eager), any T >= 1: reads history `state_in` (nullptr -> zero history), writes
// conv_out and the trailing history to `state_out` (may alias state_in).
void gdn_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream,
                      std::int32_t tp_size = 1);

inline constexpr std::int32_t kGdnMaxPackedSeqs = 32;

struct GdnPackedSeqDesc {
    std::int32_t offset      = 0;  // start token offset in packed buffers
    std::int32_t length      = 0;  // Tk >= 1
    std::int32_t active_slot = 0;  // slot in GdnStatePool
    std::int32_t cold_start  = 0;  // 1 -> initial state is zero (skip DRAM state read)
};

struct GdnPackedSeqTable {
    GdnPackedSeqDesc seqs[kGdnMaxPackedSeqs];
    std::int32_t num_seqs = 0;
};

void gdn_conv_prefill_packed(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnStatePool& pool, std::int32_t layer,
                             const GdnPackedSeqTable& table, __nv_bfloat16* conv_out,
                             cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Gating: ab FP32 [T][2*v_heads] -> g, beta FP32 [T][v_heads]. A_log, dt_bias F32 [v_heads].
void gdn_gating(const float* ab, const float* A_log, const float* dt_bias, float* g, float* beta,
                std::int32_t tokens, cudaStream_t stream, std::int32_t tp_size = 1);

// ---------------------------------------------------------------------------------------------
// Recurrence. conv_out BF16 [T][conv_channels] supplies q/k/v; g/beta FP32 [T][v_heads];
// core BF16 [T][value_dim].

// T = 1, in place on (control->source_slot, layer).
void gdn_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, __nv_bfloat16* core,
                          cudaStream_t stream);

// Batched T = 1 decode across B sequences (in place on pool[active_slots[b]], single launch).
void gdn_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                                  const std::int32_t* active_slots, __nv_bfloat16* core,
                                  cudaStream_t stream);

// T = 1..16 verify columns from (control->source_slot, layer); no state write. Column t's output
// is bit-identical to t+1 sequential gdn_recurrent_decode steps. Writes the layer's key/value/
// gate records.
void gdn_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, __nv_bfloat16* core, cudaStream_t stream);

// Batched T_per_seq = 1..16 verify across B sequences (single launch).
void gdn_recurrent_record_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdnStatePool& pool, std::int32_t layer, std::int32_t B,
                                  std::int32_t T_per_seq, const std::int32_t* active_slots,
                                  const GdnRecords& records, __nv_bfloat16* core,
                                  cudaStream_t stream);

// One launch for all 30 layers: replays record columns [0, commit) from the source slot into the
// destination slot (recurrent state and conv history = tail3(old history ‖ conv record[0:commit])).
// commit = 0 copies the source image. `width` is the record width of the step (1..16). `ctas` > 0
// runs that many CTAs, each sweeping its share of the tiles, for a background launch that leaves
// most SMs to concurrent work; 0 launches one CTA per tile. The result does not depend on it.
void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, cudaStream_t stream, std::int32_t ctas = 0,
              std::int32_t layer_begin = 0, std::int32_t layer_end = gdn_dims::kLayers);

// Batched fold across B sequences in one launch: for each sequence b, replays [0, commit_counts[b])
// from active_slots[b] into (dst_slots ? dst_slots[b] : active_slots[b]).
void gdn_fold_batched(const GdnStatePool& pool, const GdnRecords& records, std::int32_t B,
                      std::int32_t T_per_seq, const std::int32_t* active_slots,
                      const std::int32_t* commit_counts, cudaStream_t stream,
                      std::int32_t ctas = 0, std::int32_t layer_begin = 0,
                      std::int32_t layer_end = gdn_dims::kLayers,
                      const std::int32_t* dst_slots = nullptr);

// Swaps control->source_slot and control->destination_slot (single-thread kernel).
void gdn_swap_slots(GdnStepControl* control, cudaStream_t stream);

// Prefill recurrence (eager), any T >= 1: chunked WY form (chunk 64) over the leading T - T%64
// tokens with FP32 intermediates and FP32 FMA throughout, recurrent kernel for the tail.
// state_in/state_out are one layer's FP32 [v_heads][128][128] (may alias; state_in == nullptr ->
// zero initial state).
std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens, std::int32_t tp_size = 1);
void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream, std::int32_t tp_size = 1);

void gdn_prefill_packed(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                        const GdnStatePool& pool, std::int32_t layer,
                        const GdnPackedSeqTable& table, __nv_bfloat16* core,
                        void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// Gated output norm. core BF16 [T][value_dim]; z = qkvz + conv_channels with row stride z_ld
// (qkvz_ld(tp_size)); w F32 [128] (plain weight); out BF16 [T][value_dim] (may not alias core).
void gdn_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* z, std::int32_t z_ld,
                  const float* w, __nv_bfloat16* out, std::int32_t tokens, cudaStream_t stream,
                  std::int32_t tp_size = 1);

// ---------------------------------------------------------------------------------------------
// Fused GDN prefill: causal_conv1d + SiLU + gating + L2-norm + WY prepare + BK=64 ping-pong
// chunked scan + 4-CTA cluster gated out_norm (+ optional block-64 E4M3 quant for w.out).
// Eliminates ws.conv_out (16 MiB wr+rd), ws.g/beta, ws.core (8 MiB wr+rd), and (when prequantizing)
// ws.normed (8 MiB wr+rd) + separate fp8_a8_quantize launch.
struct GdnPrefillFusedOut {
    __nv_bfloat16* normed_bf16 = nullptr;  // [T][value_dim] BF16 (required if tail > 0 or !q_codes)
    std::uint8_t* q_codes      = nullptr;  // [T][value_dim] E4M3FN (optional; requires T % 64 == 0)
    float* q_scales            = nullptr;  // [value_dim/64][T] FP32 (required when q_codes != null)
};

void gdn_prefill_fused(const __nv_bfloat16* qkvz, const float* conv_w, const float* ab,
                       const float* A_log, const float* dt_bias, const float* norm_w,
                       const __nv_bfloat16* conv_state_in, __nv_bfloat16* conv_state_out,
                       const float* rec_state_in, float* rec_state_out,
                       const GdnPrefillFusedOut& out, std::int32_t tokens,
                       __nv_bfloat16* tail_conv_scratch, float* tail_g_scratch,
                       float* tail_beta_scratch, __nv_bfloat16* tail_core_scratch,
                       void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                       std::int32_t tp_size = 1);

// Speculative tree GDN kernels (M <= kSpecTreeMaxNodes = 16, 1x DRAM state load + <=3 SMEM
// checkpoints via Heavy-Child-Last DFS; bit-exact along every path in the tree).
void gdn_conv_record_tree(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                          std::int32_t layer, const SpecTreeDesc* tree_dev,
                          const GdnRecords& records, std::int32_t M, __nv_bfloat16* conv_out,
                          cudaStream_t stream);

void gdn_recurrent_record_tree(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                               const GdnStatePool& pool, std::int32_t layer,
                               const SpecTreeDesc* tree_dev, const GdnRecords& records,
                               std::int32_t M, __nv_bfloat16* core, cudaStream_t stream);

void gdn_fold_tree(const GdnStatePool& pool, const GdnRecords& records,
                   const SpecTreeCommit* commit_dev, std::int32_t width, cudaStream_t stream,
                   std::int32_t ctas = 0, std::int32_t layer_begin = 0,
                   std::int32_t layer_end = gdn_dims::kLayers);

} // namespace qwengine::kernels
