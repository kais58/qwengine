#pragma once

// Activation buffers and kernel scratch for one forward invocation of up to `max_tokens` tokens
// (the prefill chunk; decode/verify and batched decode graphs use the leading rows of the same
// buffers). GDN and QSA scratch share one region because a layer is one or the other; the MTP
// layer reuses the main scratch after the main layers finished.
#include "core/arena.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::model {

struct WorkspaceOptions {
    int32_t max_tokens        = 4096;   // prefill chunk (>= 16)
    int32_t logit_rows        = 16;     // rows of the FP32 logits buffer (>= max_decode_tokens)
    int32_t max_blocks        = 32768;  // indexer blocks (max_context / 4)
    bool dense_bf16           = false;  // size the BF16 linear workspaces too
    bool has_dflash           = false;  // allocate DFlash2 tap + block scratch
    bool has_loop             = false;  // allocate recurrent-depth loop buffers
    int32_t loop_rank         = 128;    // max(entry_rank, mixer_rank)
    int32_t tp_size           = 1;      // 1 or 2
    int32_t max_running       = 1;      // 1..32
    int32_t max_decode_tokens = 16;     // >= max(16, max_running * 8) when max_running > 1
    kernels::QsaKvFormat kv_format = kernels::QsaKvFormat::K8V8;
};

struct Workspace {
    WorkspaceOptions options;

    // Inputs (device).
    int32_t* tokens           = nullptr;  // [max_tokens + 1], next prompt token for MTP
    int32_t* positions        = nullptr;  // [max_tokens]
    int32_t* mrope_pos        = nullptr;  // [3 * (max_tokens + 4)], 3D mRoPE positions for vision
    int32_t* vision_chunk_pos = nullptr;  // [max_tokens], local chunk indices of image tokens
    uint32_t* seq             = nullptr;  // [4]

    // Residual streams and GR.
    float* X           = nullptr;  // [T][4][2048]
    __nv_bfloat16* Xn  = nullptr;  // [T][8192]
    float* inj         = nullptr;  // [T][4]
    __nv_bfloat16* r   = nullptr;  // [T][256]
    __nv_bfloat16* mix = nullptr;  // [T][2048]
    __nv_bfloat16* emb = nullptr;  // [T][2048]

    // GDN scratch (aliases the QSA scratch).
    __nv_bfloat16* qkvz     = nullptr;  // [T][12288 / tp]
    float* ab               = nullptr;  // [T][64 / tp]
    __nv_bfloat16* conv_out = nullptr;  // [T][8192 / tp]
    float* g                = nullptr;  // [T][32 / tp]
    float* beta             = nullptr;  // [T][32 / tp]
    __nv_bfloat16* core     = nullptr;  // [T][4096 / tp]
    __nv_bfloat16* normed   = nullptr;  // [T][4096 / tp]

    // QSA scratch.
    __nv_bfloat16* qkv   = nullptr;  // [T][9216 / tp]
    __nv_bfloat16* q     = nullptr;  // [T][4096 / tp]
    __nv_bfloat16* k     = nullptr;  // [T][512 / tp]
    __nv_bfloat16* idx   = nullptr;  // [T][640]
    __nv_bfloat16* q_idx = nullptr;  // [T][4][128]
    int32_t* selected    = nullptr;  // [T][512]
    int32_t* counts      = nullptr;  // [T]
    __nv_bfloat16* attn  = nullptr;  // [T][4096 / tp]

    // MoE.
    float* router           = nullptr;  // [T][260]
    __nv_bfloat16* shared_h = nullptr;  // [T][512 / tp]
    float* y_shared         = nullptr;  // [T][2048]
    kernels::MoeDecodeWorkspace moe_decode{};
    kernels::MoePrefillWorkspace moe_prefill{};

    // PLE.
    __nv_bfloat16* E        = nullptr;  // [T][2048]
    __nv_bfloat16* K        = nullptr;  // [T][8192]
    __nv_bfloat16* V        = nullptr;  // [T][2048]
    __nv_bfloat16* c_record = nullptr;  // [T][8192]

    // MTP.
    float* X_mtp         = nullptr;  // [T][4][2048]
    __nv_bfloat16* hid_n = nullptr;  // [T][8192]
    __nv_bfloat16* h     = nullptr;  // [T*4][2048]
    __nv_bfloat16* e     = nullptr;  // [T][2048]
    __nv_bfloat16* emb_n = nullptr;  // [T][2048]

    // Head & TP=2 / batched Top-K sampling scratch.
    float* logits                      = nullptr;  // [logit_rows][kVocab / tp_size]
    kernels::LocalTopKEntry* local_topk = nullptr;  // [max_decode_tokens][32]
    kernels::LocalTopKEntry* peer_topk  = nullptr;  // [max_decode_tokens][32]

    // DFlash2 (only populated when options.has_dflash is true; sized for max_running sequences).
    int32_t dflash_max_ctx_rows        = 0;        // min(max_tokens, kDflashRingCapacity)
    __nv_bfloat16* dflash_feat         = nullptr;  // [dflash_max_ctx_rows][10240]
    __nv_bfloat16* dflash_ctx          = nullptr;  // [dflash_max_ctx_rows][2048]
    __nv_bfloat16* dflash_ctx_kv       = nullptr;  // [dflash_max_ctx_rows][512]
    __nv_bfloat16* dflash_x            = nullptr;  // [max_running * 8][2048]
    __nv_bfloat16* dflash_n            = nullptr;  // [max_running * 8][2048]
    __nv_bfloat16* dflash_conv_proj    = nullptr;  // [max_running * 8][512]
    __nv_bfloat16* dflash_conv_in      = nullptr;  // [max_running * 8][2048]
    __nv_bfloat16* dflash_qkv          = nullptr;  // [max_running * 8][2560]
    __nv_bfloat16* dflash_q            = nullptr;  // [max_running * 8][2048]
    __nv_bfloat16* dflash_k            = nullptr;  // [max_running * 8][256]
    __nv_bfloat16* dflash_v            = nullptr;  // [max_running * 8][256]
    __nv_bfloat16* dflash_attn_out     = nullptr;  // [max_running * 8][2048]
    __nv_bfloat16* dflash_sub_out      = nullptr;  // [max_running * 8][2048]
    __nv_bfloat16* dflash_mlp_h        = nullptr;  // [max_running * 8][6144]
    float* dflash_attn_ws              = nullptr;  // batched split-K attention partials
    unsigned long long* dflash_topk_ws = nullptr;  // batched 2-stage top-16 partials
    float* dflash_topk_vals            = nullptr;  // [max_running * 7][16]
    int32_t* dflash_topk_ids           = nullptr;  // [max_running * 7][16]
    float* dflash_g                    = nullptr;  // [max_running * 7][256]
    int32_t* dflash_frontier           = nullptr;  // [max(4, max_running)]
    int32_t* dflash_supp_ids           = nullptr;  // [512] out-of-draft-vocab recently-used ids
    int32_t* dflash_supp_count         = nullptr;  // [4] active supplement count (<= 512)
    float* dflash_supp_logits          = nullptr;  // [7][512] supplement logits (TP=1 single-seq)
    __nv_bfloat16* dflash_feat_tree    = nullptr;  // [8][10240] winning-path compacted taps

    // Speculative tree QSA scratch (10 layers x 1-page KV + raw/blk indexer scratch, ~470 KiB).
    kernels::QsaTreeScratch qsa_tree{};

    // Loop adapter scratch (only populated when options.has_loop is true; cat/mid/delta alias GDN/QSA).
    float* loop_anchor        = nullptr;  // FP32 [T][8192]
    float* loop_s_prev        = nullptr;  // FP32 [T][8192]
    float* loop_s_ref         = nullptr;  // FP32 [T][8192]
    __nv_bfloat16* loop_cat   = nullptr;  // BF16 [T][16384]
    __nv_bfloat16* loop_mid   = nullptr;  // BF16 [T][loop_rank]
    __nv_bfloat16* loop_delta = nullptr;  // BF16 [T][8192]

    // Kernel scratch.
    void* linear_ws = nullptr; std::size_t linear_ws_bytes = 0;
    void* gdn_ws    = nullptr; std::size_t gdn_ws_bytes    = 0;
    void* ple_ws    = nullptr; std::size_t ple_ws_bytes    = 0;
    void* score_ws  = nullptr; std::size_t score_ws_bytes  = 0;
    void* attn_ws   = nullptr; std::size_t attn_ws_bytes   = 0;
    void* sample_ws = nullptr; std::size_t sample_ws_bytes = 0;
    void* accept_ws = nullptr; std::size_t accept_ws_bytes = 0;
};

class WorkspaceBuffer {
public:
    static std::size_t device_bytes(const WorkspaceOptions& options);
    // Non-owning view into a placement loan; does not initialize/overwrite resident experts.
    static Workspace view(const WorkspaceOptions& options, void* memory, std::size_t bytes);
    // Initialize GR padding each time the loan changes from expert storage to scratch.
    static void initialize(const Workspace& workspace, cudaStream_t stream);
    explicit WorkspaceBuffer(const WorkspaceOptions& options);
    WorkspaceBuffer(const WorkspaceBuffer&)            = delete;
    WorkspaceBuffer& operator=(const WorkspaceBuffer&) = delete;

    [[nodiscard]] Workspace& get() noexcept { return ws_; }
    [[nodiscard]] const Workspace& get() const noexcept { return ws_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes; }

private:
    DeviceBuffer buffer_;
    Workspace ws_;
};

}  // namespace qwengine::model
