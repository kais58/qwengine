#pragma once

// QSA (sparse attention) kernels for the 12 QSA layers and the MTP layer of Qwen3.8-Flash-Next.
//
// Per QSA layer and step the model runs, in order:
//   1. qsa_qk_norm_rope      qkv[T][13312] -> q[T][24][256], k[T][2][256]
//   2. qsa_kv_append         k, v (= qkv cols 12800.., ld 13312) -> paged KV cache
//   3. indexer_prepare       idx[T][640] -> q_idx[T][4][128]; block keys + raw-key ring
//   4. indexer_score_topk    q_idx, block keys -> selected[T][512] blocks, counts[T]
//   5. qsa_attention         q, cache, selection, gate (qkv) -> out[T][6144] (o_proj input)
//
// Conventions (all kernels):
//   * Single sequence. `positions[t]` (device int32) is the absolute position of token t;
//     positions inside one call are consecutive (positions[t] = positions[0] + t). They are read
//     on the device, so a CUDA graph captured for a fixed T replays at any position.
//   * `tokens` (T) is a host scalar baked into a captured graph (one graph per width).
//   * Kernels never allocate or synchronize; scratch comes from caller-provided workspace.
//   * RMSNorm multipliers are the pack's FP32 effective multipliers (1 + w already applied).
//   * RoPE: NeoX rotation of dims [0, 64) of each head, pairs (i, i + 32), angle
//     float(float(pos) * inv_freq[i]) with inv_freq the HF float32 table (theta 1e7, dim 64).
#include "kernels/common/spec_tree.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

// ---------------------------------------------------------------------------------------------
// 1. Query/key RMSNorm + RoPE.
// ---------------------------------------------------------------------------------------------
// qkv: bf16 [T][13312] (q_proj interleaved per head: query = cols h*512 .. h*512+255,
// gate = h*512+256 .. h*512+511; k = cols 12288..12799 as [2][256]; v = cols 12800..13311).
// q_norm/k_norm: FP32 [256] multipliers. Output q bf16 [T][24][256], k bf16 [T][2][256]:
//   x_n = bf16(x * rsqrt(mean(x^2) + 1e-6) * mult);  out = bf16(rope(x_n, positions[t])).
void qsa_qk_norm_rope(const __nv_bfloat16* qkv, const float* q_norm, const float* k_norm,
                      const int32_t* positions, int32_t tokens, __nv_bfloat16* q_out,
                      __nv_bfloat16* k_out, cudaStream_t stream, int32_t kv_heads = 2,
                      const int32_t* mrope_pos = nullptr, int32_t mrope_ld = 0,
                      const int32_t* rope_delta_dev = nullptr);

// ---------------------------------------------------------------------------------------------
// 2. Paged KV cache (one per QSA layer). Single sequence with an identity page table: token
//    position p lives in page p / 64 at page offset p % 64. Each plane is laid out
//    [page][kv_head (2)][64 tokens][leading], cinference's PageMajor layout, so a real block table
//    can be introduced later without changing the codecs.
//      K8V4 (default, 402 B per token per KV head; cinference Fp8KeyNvfp4Value):
//        k      uint8 E4M3 codes [pages][2][64][256]   of H·k (normalized Sylvester H256)
//        k_scale FP16           [pages][2][64]        scale = fp16(absmax / 448)
//        v      uint8 packed E2M1 [pages][2][64][128] of H·v (element 2j low nibble)
//        v_scale uint8 E4M3     [pages][2][64][16]    per 16-element group, scale = absmax / 6
//      K8V8 (516 B per token per KV head): K exactly as K8V4; V like K:
//        v      uint8 E4M3 codes [pages][2][64][256]   of H·v
//        v_scale FP16           [pages][2][64]        scale = fp16(absmax / 448) per (token, head)
//      BF16 (validation option): k, v bf16 [pages][2][64][256]; k_scale = v_scale = nullptr.
// ---------------------------------------------------------------------------------------------
enum class QsaKvFormat : int32_t { K8V4 = 0, BF16 = 1, K8V8 = 2 };

struct QsaKvCache {
    QsaKvFormat format = QsaKvFormat::K8V4;
    int32_t capacity_tokens = 0;  // multiple of 64
    void* k = nullptr;
    void* v = nullptr;
    void* k_scale = nullptr;
    void* v_scale = nullptr;
    int32_t kv_heads = 2;
    int32_t num_pages = 0;
};

inline constexpr int32_t kQsaKvPageTokens = 64;

// Bytes per token per layer (all local KV heads): kv_heads=2 -> K8V4 804, K8V8 1032, BF16 2048.
size_t qsa_kv_bytes_per_token(QsaKvFormat format, int32_t kv_heads = 2);
// Bytes of one layer's cache for `capacity_tokens` (rounded up to whole 64-token pages, every
// plane offset and total size 256-byte aligned).
size_t qsa_kv_layer_bytes(QsaKvFormat format, int32_t capacity_tokens, int32_t kv_heads = 2);
// Carves the planes out of one allocation of qsa_kv_layer_bytes(format, capacity, kv_heads) bytes
// (base 256-byte aligned). capacity_tokens is rounded up to a page multiple.
QsaKvCache qsa_kv_cache_view(QsaKvFormat format, void* base, int32_t capacity_tokens,
                             int32_t kv_heads = 2);
// Byte extents of those planes in address order: k, k_scale, v, v_scale (BF16: k, v; then two
// empty planes). Every plane offset is 256-byte aligned.
struct QsaKvPlane {
    std::size_t offset = 0;
    std::size_t bytes = 0;
};
std::array<QsaKvPlane, 4> qsa_kv_planes(QsaKvFormat format, int32_t capacity_tokens,
                                        int32_t kv_heads = 2);

// Writes token t's K/V at positions[t] (identity-mapped when block_table == nullptr).
void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   int64_t v_ld, const int32_t* positions, int32_t tokens, cudaStream_t stream,
                   const int32_t* block_table = nullptr);

// Batched KV append across B sequences, each T_per_seq tokens, using block_tables[B][max_pages].
void qsa_kv_append_batched(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int64_t v_ld, const int32_t* positions, const int32_t* block_tables,
                           int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                           cudaStream_t stream);

// Fused Q/K RMSNorm + RoPE + paged KV append (K8V8 runs in one launch without materializing
// k_scratch; K8V4/BF16 fall back to qsa_qk_norm_rope + qsa_kv_append using k_scratch).
void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm, const int32_t* positions,
                                int32_t tokens, __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                cudaStream_t stream, const int32_t* block_table = nullptr,
                                const int32_t* mrope_pos = nullptr, int32_t mrope_ld = 0,
                                const int32_t* rope_delta_dev = nullptr);

// Batched fused Q/K RMSNorm + RoPE + paged KV append across B sequences, each T_per_seq tokens.
void qsa_qk_norm_rope_kv_append_batched(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                        const float* q_norm, const float* k_norm,
                                        const int32_t* positions, const int32_t* block_tables,
                                        int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                                        __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                        cudaStream_t stream,
                                        const int32_t* rope_deltas = nullptr);

// ---------------------------------------------------------------------------------------------
// 3. Indexer prepare.
// ---------------------------------------------------------------------------------------------
// Per-layer indexer state:
//   ring        bf16 [16][128]          raw key of position p at slot p % 16
//   block_keys  bf16 [max_blocks][128]  block b = RoPE(k_norm(bf16(mean_fp32(raw[4b..4b+3]))), 4b)
// Zero-initialize nothing: every slot is written before it is read.
size_t indexer_state_bytes(int32_t capacity_tokens);  // ring + block keys for capacity/4 blocks

// idx: bf16 [T][640] = 4 query heads x 128 | raw key x 128. q_norm/k_norm: FP32 [128].
// Outputs q_idx bf16 [T][4][128] = bf16(rope(bf16(rmsnorm(q_h) * q_norm), positions[t])).
// For every position p in the batch with p % 4 == 3, writes block_keys[p / 4]; raw keys of
// in-batch positions come from `idx`, earlier ones from the ring. Afterwards the ring holds the
// raw keys of the batch's last min(T, 16) positions.
//
// Rollback safety. A verify batch of T tokens at positions p0 .. p0+T-1 may later commit only
// n >= 1 of them; the next batch starts at p0+n and reads the ring only for positions in
// [4*floor((p0+n)/4), p0+n), i.e. at most 3 positions back, all >= p0+n-3 >= p0-2.
//   * Positions >= p0 among them are committed (< p0+n) and were written correctly by this batch.
//   * Positions p0-2 .. p0-1 sit in slots (p0-2) % 16, (p0-1) % 16, which this batch overwrites
//     only if p0+j == p0-k (mod 16) for some j < T, k <= 2, i.e. j >= 14: never for T <= 14.
// Block keys of rejected positions are garbage but are rewritten when the positions are
// re-processed, before any later query can select them (a query at p only scores b < (p+1)/4).
// So verify batches of up to 14 tokens are rollback safe; qwengine uses <= 9 (graph widths) and the
// plan's bound of 12 holds. Prefill batches (any T) are always fully committed.
void indexer_prepare(const __nv_bfloat16* idx, const int32_t* positions, int32_t tokens,
                     const float* q_norm, const float* k_norm, __nv_bfloat16* ring,
                     __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, cudaStream_t stream,
                     const int32_t* block_table = nullptr, const int32_t* mrope_pos = nullptr,
                     int32_t mrope_ld = 0, const int32_t* rope_delta_dev = nullptr);

// Batched indexer prepare across B sequences (each T_per_seq tokens). `indexer_rings` is
// `[max_slots][16][128]` indexed by `active_slots[b]` (or `b` if `active_slots == nullptr`).
// Completed block `blk` of sequence `b` writes `block_keys[(block_tables[b][blk>>4]<<4)|(blk&15)]`.
void indexer_prepare_batched(const __nv_bfloat16* idx, const int32_t* positions,
                             const int32_t* active_slots, const int32_t* block_tables,
                             int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                             const float* q_norm, const float* k_norm,
                             __nv_bfloat16* indexer_rings, __nv_bfloat16* block_keys,
                             __nv_bfloat16* q_idx, cudaStream_t stream,
                             const int32_t* rope_deltas = nullptr);

// ---------------------------------------------------------------------------------------------
// 4. Indexer score + top-k.
// ---------------------------------------------------------------------------------------------
// For query t at position p: nb = (p + 1) / 4 complete blocks; score_b = sum_h relu(q_h . k_b)
// / sqrt(128) (FP32, from bf16 inputs); select the top min(512, nb) blocks (exact ties -> lower
// block id), written sorted ascending to selected[t][0 .. counts[t]) (int32 [T][512]).
// When nb <= 512 every block is selected (dense; scores are not computed): selected = 0..nb-1,
// counts = nb. The attention kernel recognizes the dense case from positions alone.
// `max_blocks` is a host bound >= nb of every query in the call (decode graphs: capacity / 4;
// prefill: (last position + 1) / 4); it sizes the grid and the scores workspace row stride.
// Queries are processed 256 at a time through an FP32 scores workspace [min(T,256)][max_blocks
// rounded up to 4]. Selection is exact: a sampled threshold compacts ~1-2K candidates per query,
// with a full radix-select fallback (taken when sampling misjudges the threshold, or always when
// nb > 65536, i.e. contexts above 256K).
size_t indexer_score_workspace_bytes(int32_t tokens, int32_t max_blocks);
void indexer_score_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                        const int32_t* positions, int32_t tokens, int32_t max_blocks,
                        void* workspace, size_t workspace_bytes, int32_t* selected,
                        int32_t* counts, cudaStream_t stream,
                        const int32_t* block_table = nullptr);

// Batched indexer score + top-k across B sequences (each T_per_seq tokens), reading paged
// `block_keys` through `block_tables[B][max_pages_per_seq]`.
void indexer_score_topk_batched(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                                const int32_t* positions, const int32_t* block_tables,
                                int32_t max_pages_per_seq, int32_t B, int32_t T_per_seq,
                                int32_t max_blocks, void* workspace, size_t workspace_bytes,
                                int32_t* selected, int32_t* counts, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// 5. Sparse attention.
// ---------------------------------------------------------------------------------------------
// Query t at position p attends to the keys of its selected blocks (4 tokens each) plus the tail
// [4*nb, p] (dense: all of 0..p when nb <= 512), at most 2051 keys. One CTA per (token, KV head,
// split) covers that KV head's 8 query heads; keys/values are gathered from the paged cache into
// shared memory, 32 keys per step, with FP32 online softmax (scale 1/16).
// Output: out[t][h*256+d] = bf16(attn * sigmoid(gate)), gate = qkv cols h*512+256+d.
// For small T the key range is split across `qsa_attention_splits(T, kv_heads)` CTAs with an FP32
// merge. `qsa_attention_workspace_bytes(max_tokens, kv_heads)` covers 1..max_tokens tokens.
int32_t qsa_attention_splits(int32_t tokens, int32_t kv_heads = 2);
size_t qsa_attention_workspace_bytes(int32_t max_tokens, int32_t kv_heads = 2);
void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q, const __nv_bfloat16* qkv,
                   const int32_t* positions, const int32_t* selected, const int32_t* counts,
                   int32_t tokens, void* workspace, size_t workspace_bytes, __nv_bfloat16* out,
                   cudaStream_t stream, const int32_t* block_table = nullptr);

// Batched sparse attention across B sequences (each T_per_seq tokens) in one CUDA-graph-capturable
// attention (+ split-merge) launch using `block_tables[B][max_pages_per_seq]`.
void qsa_attention_batched(const QsaKvCache& cache, const __nv_bfloat16* q,
                           const __nv_bfloat16* qkv, const int32_t* positions,
                           const int32_t* selected, const int32_t* counts,
                           const int32_t* block_tables, int32_t max_pages_per_seq,
                           int32_t B, int32_t T_per_seq, void* workspace, size_t workspace_bytes,
                           __nv_bfloat16* out, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// 6. Packed multi-sequence prefill (variable Tk per sequence, up to kQsaMaxPackedSeqs).
// ---------------------------------------------------------------------------------------------
inline constexpr int32_t kQsaMaxPackedSeqs = 32;

struct QsaPackedSeqDesc {
    int32_t offset             = 0;        // start token in packed [0..M_total)
    int32_t length             = 0;        // Tk >= 1
    int32_t start_pos          = 0;        // logical position of token 0
    int32_t active_slot        = 0;        // slot index for indexer_rings[slot]
    const int32_t* block_table = nullptr;  // device [max_pages_per_seq]
};

struct QsaPackedSeqTable {
    QsaPackedSeqDesc seqs[kQsaMaxPackedSeqs];
    int32_t num_seqs = 0;
};

void qsa_qk_norm_rope_kv_append_packed(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                       const float* q_norm, const float* k_norm,
                                       const int32_t* positions, const QsaPackedSeqTable& table,
                                       __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                       cudaStream_t stream);

void indexer_prepare_packed(const __nv_bfloat16* idx, const int32_t* positions,
                            const QsaPackedSeqTable& table, const float* q_norm,
                            const float* k_norm, __nv_bfloat16* indexer_rings,
                            __nv_bfloat16* block_keys, __nv_bfloat16* q_idx,
                            cudaStream_t stream);

void qsa_attention_packed(const QsaKvCache& cache, const __nv_bfloat16* q,
                          const __nv_bfloat16* qkv, const int32_t* positions,
                          const int32_t* selected, const int32_t* counts,
                          const QsaPackedSeqTable& table, void* workspace,
                          size_t workspace_bytes, __nv_bfloat16* out, cudaStream_t stream);

// ---------------------------------------------------------------------------------------------
// 7. Speculative tree QSA scratch, forward, and winning-path commit (race-free, bit-exact at
//    all context lengths 0..1M and across K8V8, K8V4, and BF16 formats).
// ---------------------------------------------------------------------------------------------
inline constexpr int32_t kQsaTreeLayers = 10;

struct QsaTreeScratch {
    QsaKvCache kv[kQsaTreeLayers];                    // 1-page (64-tok) scratch KV per QSA layer
    __nv_bfloat16* idx_raw[kQsaTreeLayers] = {};      // [kSpecTreeMaxNodes][128]
    __nv_bfloat16* idx_blk[kQsaTreeLayers] = {};      // [kSpecTreeMaxNodes][2][128]
};

struct QsaTreeCommitTable {
    void* dst_k[kQsaTreeLayers]                     = {};
    void* dst_v[kQsaTreeLayers]                     = {};
    void* dst_ks[kQsaTreeLayers]                    = {};
    void* dst_vs[kQsaTreeLayers]                    = {};
    const void* src_k[kQsaTreeLayers]               = {};
    const void* src_v[kQsaTreeLayers]               = {};
    const void* src_ks[kQsaTreeLayers]              = {};
    const void* src_vs[kQsaTreeLayers]              = {};
    __nv_bfloat16* dst_ring_pool[kQsaTreeLayers]    = {};  // [max_slots][16][128]
    __nv_bfloat16* dst_block_keys[kQsaTreeLayers]   = {};  // [kv_pages * 16][128]
    const __nv_bfloat16* src_idx_raw[kQsaTreeLayers] = {}; // [kSpecTreeMaxNodes][128]
    const __nv_bfloat16* src_idx_blk[kQsaTreeLayers] = {}; // [kSpecTreeMaxNodes][2][128]
    int32_t num_layers                              = 0;
};

size_t qsa_tree_scratch_bytes(QsaKvFormat format, int32_t kv_heads);
QsaTreeScratch qsa_tree_scratch_bind(QsaKvFormat format, int32_t kv_heads, void* base,
                                     size_t bytes);

// RMSNorm + RoPE (at positions[u]) + append node u's K/V into 1-page `tree_kv` at (page=0, off=u).
void qsa_qk_norm_rope_tree_append(const QsaKvCache& tree_kv, const __nv_bfloat16* qkv,
                                  const float* q_norm, const float* k_norm,
                                  const int32_t* positions, int32_t M, __nv_bfloat16* q_out,
                                  __nv_bfloat16* k_scratch, cudaStream_t stream,
                                  const int32_t* rope_delta_dev = nullptr);

// Computes q_idx[u] at pos = tree->pos0 + depth[u], saves raw indexer keys into `tree_idx_raw[u]`,
// and computes up to 2 branch-specific completed block keys `tree_idx_blk[u][0..1]` without
// mutating `ring_pool` or `block_keys`.
void indexer_prepare_tree(const __nv_bfloat16* idx, const SpecTreeDesc* tree_dev, int32_t M,
                          const float* q_norm, const float* k_norm,
                          const __nv_bfloat16* ring_pool, __nv_bfloat16* tree_idx_raw,
                          __nv_bfloat16* tree_idx_blk, __nv_bfloat16* q_idx, cudaStream_t stream,
                          const int32_t* rope_delta_dev = nullptr);

// Scores all committed blocks 0..p0/4-1 from `block_keys`, patches branch-local completed blocks
// from `tree_idx_blk`, and selects exact top-512 blocks for every tree node.
void indexer_score_topk_tree(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                             const __nv_bfloat16* tree_idx_blk, const int32_t* positions,
                             const SpecTreeDesc* tree_dev, int32_t M, int32_t max_blocks,
                             void* workspace, size_t workspace_bytes, int32_t* selected,
                             int32_t* counts, cudaStream_t stream,
                             const int32_t* block_table = nullptr);

// Tree sparse attention: reads p < tree->pos0 from paged `cache`, and p >= tree->pos0 from
// 1-page `tree_kv` at offset `tree->ancestors[u][p - pos0]`.
void qsa_attention_tree(const QsaKvCache& cache, const QsaKvCache& tree_kv,
                        const __nv_bfloat16* q, const __nv_bfloat16* qkv, const int32_t* positions,
                        const SpecTreeDesc* tree_dev, const int32_t* selected,
                        const int32_t* counts, int32_t M, void* workspace, size_t workspace_bytes,
                        __nv_bfloat16* out, cudaStream_t stream,
                        const int32_t* block_table = nullptr);

// Single-launch winning-path commit across all QSA layers (runs on bg_stream): copies only the
// committed path nodes `commit_dev->path[0..count-1]` from `QsaTreeScratch` into paged KV cache,
// per-slot indexer rings, and paged indexer block_keys.
void qsa_tree_commit(const QsaTreeCommitTable& table, QsaKvFormat format, int32_t kv_heads,
                     const SpecTreeCommit* commit_dev, const int32_t* block_table_dev,
                     cudaStream_t stream);

}  // namespace qwengine::kernels
