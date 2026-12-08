#include "model/forward.h"
#include "model/step_kernels.h"

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/loop/loop_ops.h"
#include "kernels/mtp/mtp.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "kernels/vision/vision.h"
#include "model/step_kernels.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

k::Fp8RowWeight fp8(const Fp8Weight& w) { return {w.codes, w.scales, w.n, w.k}; }
k::Bf16Weight bf16(const Bf16Weight& w) { return {w.data, w.n, w.k}; }

// Dedicated non-conflicting RDMA slot per layer sub-block (small slots 0..79 for T<=256,
// double-buffered large slots 128/129 for prefill T>256; 82/83 reserved for MTP if ever used).
std::uint32_t tp2_ar_slot(int32_t layer_idx, bool is_mlp, int32_t T) {
    if (layer_idx < 0) return is_mlp ? 83u : 82u;
    const std::uint32_t id = static_cast<std::uint32_t>(2 * layer_idx + (is_mlp ? 1 : 0));
    return (T <= 256) ? id : (128u + (id & 1u));
}

int32_t moe_decode_max_m() noexcept {
    static const int32_t cap = [] {
        const char* env = std::getenv("QWENGINE_MOE_DECODE_MAX_M");
        if (env == nullptr || env[0] == '\0') return k::kMoeDecodeMaxTokens;
        return std::clamp<int32_t>(std::atoi(env), 0, k::kMoeDecodeMaxTokens);
    }();
    return cap;
}

int32_t aux_stream_max_tokens() noexcept {
    static const int32_t cap = [] {
        int32_t a8_min = 256;
        if (const char* a8_env = std::getenv("QWENGINE_FP8_A8_MIN_TOKENS");
            a8_env != nullptr && a8_env[0] != '\0') {
            const int32_t parsed = std::atoi(a8_env);
            if (parsed >= 0) a8_min = parsed;
        }
        int32_t want = 128;
        if (const char* env = std::getenv("QWENGINE_AUX_MAX_TOKENS");
            env != nullptr && env[0] != '\0') {
            want = std::atoi(env);
        }
        return std::clamp<int32_t>(want, 0, std::max<int32_t>(0, a8_min - 1));
    }();
    return cap;
}

constexpr int32_t kPrefillArStripeT = 256;

int32_t effective_prefill_stripe_t(int32_t T) noexcept {
    int32_t st = kPrefillArStripeT;
    while (st < T && ((T + st - 1) / st) > 16) st *= 2;
    return st;
}

std::uint32_t tp2_large_trailer_base(std::uint32_t slot) noexcept {
    return (slot == 128u) ? 96u : 112u;
}

struct ResolvedStepLoop {
    int32_t passes = 1;
    float cd_omega = 0.0f;
    bool ref_first = true;
    bool do_cd     = false;
};

ResolvedStepLoop resolve_step_loop(const LoopWeights* lw, int32_t depth_override,
                                   float cd_omega_override, int8_t cd_ref_override,
                                   const float* cd_omega_dev) {
    ResolvedStepLoop r;
    if (!lw || !lw->loaded()) {
        if (depth_override > 1) {
            throw std::invalid_argument("Forward: loop_depth > 1 requires a loaded loop adapter");
        }
        return r;
    }
    const LoopConfig& lc = lw->config();
    const int32_t P      = (depth_override > 0) ? depth_override : lc.num_passes;
    if (P > lw->num_passes()) {
        throw std::invalid_argument("Forward: loop_depth exceeds loaded adapter num_passes");
    }
    if (P <= 1) return r;
    r.passes    = P;
    r.cd_omega  = (cd_omega_override >= 0.0f) ? cd_omega_override : lc.loop_cd_omega;
    r.ref_first = (cd_ref_override >= 0) ? (cd_ref_override != 0) : lc.loop_cd_ref_first;
    r.do_cd     = (cd_omega_dev != nullptr) || (r.cd_omega != 0.0f);
    return r;
}

}  // namespace

Forward::Forward(const ForwardContext& ctx) : Forward() {
    ctx_ = ctx;
    if (!ctx_.weights || !ctx_.state || !ctx_.ws || !ctx_.cublas) {
        throw std::invalid_argument("Forward: weights, state, workspace and cublas are required");
    }
    if (ctx_.tp_size != 1 && ctx_.tp_size != 2) {
        throw std::invalid_argument("Forward: tp_size must be 1 or 2");
    }
    if (ctx_.tp_size > 1 && ctx_.comm == nullptr) {
        throw std::invalid_argument("Forward: TP=2 requires a non-null RdmaTransport");
    }
    if (ctx_.dense_bf16 && !ctx_.weights->has_bf16()) {
        throw std::invalid_argument("Forward: dense_bf16 requires BF16 weight copies");
    }
    if (ctx_.bg_stream) {
        check(cudaEventCreateWithFlags(&bg_fork_, cudaEventDisableTiming), "bg fork event");
        check(cudaEventCreateWithFlags(&bg_join_, cudaEventDisableTiming), "bg join event");
    }
    if (ctx_.aux_stream && !ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8) {
        check(cudaEventCreateWithFlags(&aux_fork_, cudaEventDisableTiming), "aux fork event");
        check(cudaEventCreateWithFlags(&aux_join_, cudaEventDisableTiming), "aux join event");
    }
}

Forward::~Forward() {
    if (bg_fork_) cudaEventDestroy(bg_fork_);
    if (bg_join_) cudaEventDestroy(bg_join_);
    if (aux_fork_) cudaEventDestroy(aux_fork_);
    if (aux_join_) cudaEventDestroy(aux_join_);
}

cudaStream_t Forward::fork_background(cudaStream_t s) {
    if (!bg_fork_) return nullptr;
    check(cudaEventRecord(bg_fork_, s), "bg fork");
    check(cudaStreamWaitEvent(ctx_.bg_stream, bg_fork_, 0), "bg fork wait");
    bg_pending_ = true;
    return ctx_.bg_stream;
}

void Forward::join_background(cudaStream_t s) {
    if (!bg_pending_) return;
    check(cudaEventRecord(bg_join_, ctx_.bg_stream), "bg join");
    check(cudaStreamWaitEvent(s, bg_join_, 0), "bg join wait");
    bg_pending_ = false;
}

cudaStream_t Forward::fork_aux(Pass pass, int32_t T, cudaStream_t s) {
    // Overlap aux_stream whenever FP8 stays on A16 (T < a8_min_tokens, never touches ws.linear_ws).
    if (!aux_fork_ || pass == Pass::Prefill || T > aux_stream_max_tokens()) return nullptr;
    check(cudaEventRecord(aux_fork_, s), "aux fork");
    check(cudaStreamWaitEvent(ctx_.aux_stream, aux_fork_, 0), "aux fork wait");
    return ctx_.aux_stream;
}

void Forward::join_aux(cudaStream_t s) {
    check(cudaEventRecord(aux_join_, ctx_.aux_stream), "aux join");
    check(cudaStreamWaitEvent(s, aux_join_, 0), "aux join wait");
}

bool Forward::can_pipe_tp2_ar_gr(int32_t T, Pass pass, std::uint32_t slot,
                                 const GrWeights* next_gr, bool ablate) const {
    if (ctx_.tp_size != 2 || pass != Pass::Prefill || ctx_.dense_bf16 ||
        ctx_.fp8_path == k::Fp8LinearPath::A16 || next_gr == nullptr || ablate ||
        gr_read_hook_ || (slot != 128u && slot != 129u)) {
        return false;
    }
    const int32_t stripe_T    = effective_prefill_stripe_t(T);
    const int32_t num_stripes = (T + stripe_T - 1) / stripe_T;
    if (T < 512 || num_stripes < 1 || num_stripes > 16) return false;
    if (!k::linear_fp8_has_a8(next_gr->down.n, next_gr->down.k)) return false;
    if (k::linear_fp8_a8_min_tokens(next_gr->down.n, next_gr->down.k) > T) return false;
    const char* env = std::getenv("QWENGINE_PREFILL_PIPE_AR_GR");
    return (env == nullptr || std::strcmp(env, "0") != 0);
}

void Forward::tp2_consume_ar_stripes(std::uint32_t slot, float* target_X, int32_t T,
                                     int32_t stripe_T, const GrWeights* next_gr, bool pipe_gr,
                                     bool ablate, cudaStream_t s) {
    constexpr std::uint32_t kRowBytes = dims::kHidden * sizeof(__nv_bfloat16);
    const auto h                      = ctx_.comm->device_handle();
    const std::uint32_t trailer_base  = tp2_large_trailer_base(slot);
    const std::uint32_t num_stripes   = static_cast<std::uint32_t>((T + stripe_T - 1) / stripe_T);
    Workspace& ws                     = *ctx_.ws;
    const bool fuse_norm = (T > k::kGrNormDownMaxTokens) && (next_gr != nullptr) && !ablate;

    for (std::uint32_t si = 0; si < num_stripes; ++si) {
        const int32_t t_off              = static_cast<int32_t>(si) * stripe_T;
        const int32_t t_len              = std::min<int32_t>(stripe_T, T - t_off);
        const std::uint32_t stripe_bytes = static_cast<std::uint32_t>(t_len) * kRowBytes;
        const comm::StripeWaitParams wp{trailer_base + si, num_stripes - 1u - si, stripe_bytes};

        const float* inj_s = ws.inj + std::size_t(t_off) * dims::kStreams;
        float* x_s         = target_X + std::size_t(t_off) * dims::kStreamHidden;

        if (pipe_gr && next_gr != nullptr) {
            const std::size_t q_codes_bytes =
                ((std::size_t(t_len) * dims::kStreamHidden + 255u) & ~std::size_t(255u));
            const std::size_t q_scales_bytes =
                ((std::size_t(t_len) * (dims::kStreamHidden / 64u) * sizeof(float) + 255u) &
                 ~std::size_t(255u));
            auto* q_codes  = static_cast<std::uint8_t*>(ws.linear_ws);
            auto* q_scales = reinterpret_cast<float*>(q_codes + q_codes_bytes);
            void* gr_scratch = q_codes + q_codes_bytes + q_scales_bytes;
            const std::size_t gr_scratch_bytes =
                ws.linear_ws_bytes > (q_codes_bytes + q_scales_bytes)
                    ? (ws.linear_ws_bytes - (q_codes_bytes + q_scales_bytes))
                    : 0u;

            comm::GrNormNextQuantParams np{};
            np.hc_norm     = next_gr->hc_norm.data;
            np.inject      = next_gr->inject.data;
            np.Xn          = ws.Xn;
            np.inj_out     = ws.inj + std::size_t(t_off) * dims::kStreams;
            np.Xn_q_codes  = q_codes;
            np.Xn_q_scales = q_scales;
            comm::launch_tp2_sum_gr_write_norm_stripe(
                s, h, slot, t_off, t_len, inj_s, x_s, np, /*stream_x=*/true, &wp);

            if ((t_len % 16) == 0 && gr_scratch_bytes >= k::gr_read_a8_scratch_bytes(t_len)) {
                k::gr_read_a8_prequantized(
                    q_codes, q_scales, ws.Xn, t_len, next_gr->down.codes, next_gr->down.scales,
                    next_gr->up.codes, next_gr->up.scales,
                    ws.mix + std::size_t(t_off) * dims::kHidden, gr_scratch, gr_scratch_bytes, s,
                    /*discard_xn_q=*/true, /*discard_xn=*/true);
            } else {
                k::linear_fp8(ws.Xn, t_len, fp8(next_gr->down),
                              k::linear_silu_quarter(ws.r + std::size_t(t_off) * dims::kGrLowRankPadded),
                              ws.linear_ws, ws.linear_ws_bytes, s, k::Fp8LinearPath::A8Prequantized);
                const k::Fp8LinearPath up_path =
                    (t_len >= 64 && k::linear_fp8_has_a8(next_gr->up.n, next_gr->up.k) &&
                     ctx_.fp8_path != k::Fp8LinearPath::A16)
                        ? k::Fp8LinearPath::A8
                        : ctx_.fp8_path;
                k::linear_fp8(ws.r + std::size_t(t_off) * dims::kGrLowRankPadded, t_len,
                              fp8(next_gr->up),
                              k::linear_gr_mix(ws.mix + std::size_t(t_off) * dims::kHidden, ws.Xn),
                              ws.linear_ws, ws.linear_ws_bytes, s, up_path);
            }
        } else if (fuse_norm) {
            comm::GrNormNextQuantParams np{};
            np.hc_norm = next_gr->hc_norm.data;
            np.inject  = next_gr->inject.data;
            np.Xn      = ws.Xn + std::size_t(t_off) * dims::kStreamHidden;
            np.inj_out = ws.inj + std::size_t(t_off) * dims::kStreams;
            comm::launch_tp2_sum_gr_write_norm_stripe(
                s, h, slot, t_off, t_len, inj_s, x_s, np, /*stream_x=*/false, &wp);
        } else {
            comm::launch_tp2_sum_gr_write_stripe(s, h, slot, t_off, t_len, inj_s, x_s, &wp);
        }
    }
}

void Forward::tp2_prefill_attn_proj_and_ar(std::uint32_t slot, const __nv_bfloat16* act_in,
                                           const Fp8Weight& w_proj, float* target_X, int32_t T,
                                           Pass pass, const GrWeights* next_gr, bool ablate,
                                           cudaStream_t s) {
    const auto h  = ctx_.comm->device_handle();
    Workspace& ws = *ctx_.ws;
    auto* tx_ptr  = h.tx_buf_as<__nv_bfloat16>(slot);

    const bool large_prefill =
        (pass == Pass::Prefill) && !ctx_.dense_bf16 && (T >= 512) &&
        (slot == 128u || slot == 129u);
    if (!large_prefill) {
        dense(act_in, T, w_proj, k::linear_store_bf16(tx_ptr), s);
        if (T > k::kGrNormDownMaxTokens && next_gr != nullptr && !ablate) {
            const comm::GrNormNextParams np{next_gr->hc_norm.data, next_gr->inject.data, ws.Xn,
                                            ws.inj};
            comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj, target_X, T, np);
        } else {
            comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, target_X, T);
        }
        return;
    }

    // 2-half producer-overlapped bit-exact BF16 AllReduce + 256-token L2-hot consumer stripes:
    // Half 0 RDMA overlaps with Half 1 output projection; Half 1 RDMA overlaps with Half 0 GR.
    constexpr std::uint32_t kRowBytes = dims::kHidden * sizeof(__nv_bfloat16);
    const int32_t stripe_T            = effective_prefill_stripe_t(T);
    const int32_t total_stripes       = (T + stripe_T - 1) / stripe_T;
    const int32_t half_stripes        = std::max<int32_t>(1, total_stripes / 2);
    const int32_t half_T              = half_stripes * stripe_T;
    const std::uint32_t tbase         = tp2_large_trailer_base(slot);

    std::uint32_t si = 0;
    for (int32_t c_off = 0; c_off < T; c_off += half_T) {
        const int32_t c_len      = std::min<int32_t>(half_T, T - c_off);
        const int32_t n_stripes  = (c_len + stripe_T - 1) / stripe_T;
        const int32_t last_s_len = c_len - (n_stripes - 1) * stripe_T;
        dense(act_in + std::size_t(c_off) * std::size_t(w_proj.k), c_len, w_proj,
              k::linear_store_bf16(tx_ptr + std::size_t(c_off) * dims::kHidden), s);
        comm::launch_tp2_signal_stripes_range(
            s, h, slot, static_cast<std::uint32_t>(c_off) * kRowBytes,
            static_cast<std::uint32_t>(n_stripes),
            static_cast<std::uint32_t>(stripe_T) * kRowBytes,
            static_cast<std::uint32_t>(last_s_len) * kRowBytes, tbase + si);
        si += static_cast<std::uint32_t>(n_stripes);
    }

    const bool pipe_gr = can_pipe_tp2_ar_gr(T, pass, slot, next_gr, ablate);
    tp2_consume_ar_stripes(slot, target_X, T, stripe_T, next_gr, pipe_gr, ablate, s);
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Fp8Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (ctx_.dense_bf16) {
        k::linear_bf16(x, T, {w.bf16, w.n, w.k}, ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    } else {
        const k::Fp8LinearPath path =
            !k::linear_fp8_has_a8(w.n, w.k) ? k::Fp8LinearPath::Auto : ctx_.fp8_path;
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, path);
    }
}

void Forward::dense(const __nv_bfloat16* x, int32_t T, const Bf16Weight& w,
                    const k::LinearEpilogueParams& ep, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::linear_bf16(x, T, bf16(w), ep, ctx_.cublas, ws.linear_ws, ws.linear_ws_bytes, s);
}

void Forward::embed(const StepIo& io, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, io.T, ws.X, nullptr, s);
    if (io.vision_count > 0 && io.vision_embeds != nullptr && io.vision_chunk_pos != nullptr) {
        k::vision_embed_scatter(io.vision_embeds, io.vision_chunk_pos, io.vision_count, ws.X, s);
    }
}

void Forward::gr_front(const float* X, int32_t T, const float* hc_norm,
                       const __nv_bfloat16* inject, const Fp8Weight& down, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    if (!ctx_.dense_bf16 && ctx_.fp8_path != k::Fp8LinearPath::A8 && T <= k::kGrNormDownMaxTokens) {
        k::gr_norm_down(X, T, hc_norm, inject, down.codes, down.scales, ws.Xn,
                        inject ? ws.inj : nullptr, ws.r, s);
        return;
    }
    k::gr_norm(X, T, hc_norm, inject, ws.Xn, inject ? ws.inj : nullptr, s);
    dense(ws.Xn, T, down, k::linear_silu_quarter(ws.r), s);
}

void Forward::gr_read(const GrWeights& w, const float* X, int32_t T, cudaStream_t s,
                      bool skip_norm, bool prequantized) {
    Workspace& ws = *ctx_.ws;
    const bool use_fused_a8 =
        !ctx_.dense_bf16 && (ctx_.fp8_path != k::Fp8LinearPath::A16) && !gr_read_hook_ &&
        ((!skip_norm) || prequantized) &&
        ((ctx_.fp8_path == k::Fp8LinearPath::A8) ||
         (T >= k::linear_fp8_a8_min_tokens(w.down.n, w.down.k)));
    if (use_fused_a8) {
        const std::size_t q_codes_bytes =
            ((std::size_t(T) * dims::kStreamHidden + 255u) & ~std::size_t(255u));
        const std::size_t q_scales_bytes =
            ((std::size_t(T) * (dims::kStreamHidden / 64u) * sizeof(float) + 255u) &
             ~std::size_t(255u));
        const std::size_t q_used = q_codes_bytes + q_scales_bytes;
        if (ws.linear_ws_bytes >= q_used) {
            auto* q_codes  = static_cast<std::uint8_t*>(ws.linear_ws);
            auto* q_scales = reinterpret_cast<float*>(q_codes + q_codes_bytes);
            if (!skip_norm) {
                k::gr_norm_quant(X, T, w.hc_norm.data, w.inject.data, ws.Xn,
                                 w.inject.data ? ws.inj : nullptr, q_codes, q_scales, s);
            }
            const std::size_t tail_bytes = ws.linear_ws_bytes - q_used;
            const std::size_t need_full  = k::gr_read_a8_scratch_bytes(T);
            void* scratch                = ws.r;
            std::size_t scratch_bytes =
                std::size_t(ws.options.max_tokens) * dims::kGrLowRankPadded * sizeof(__nv_bfloat16);
            if (tail_bytes >= need_full) {
                scratch       = q_codes + q_used;
                scratch_bytes = tail_bytes;
            }
            k::gr_read_a8_prequantized(q_codes, q_scales, ws.Xn, T, w.down.codes, w.down.scales,
                                       w.up.codes, w.up.scales, ws.mix, scratch, scratch_bytes, s,
                                       /*discard_xn_q=*/true, /*discard_xn=*/true);
            return;
        }
    }
    if (skip_norm) {
        dense(ws.Xn, T, w.down, k::linear_silu_quarter(ws.r), s);
    } else {
        gr_front(X, T, w.hc_norm.data, w.inject.data, w.down, s);
    }
    dense(ws.r, T, w.up, k::linear_gr_mix(ws.mix, ws.Xn), s);
}

void Forward::final_mixer(const MixerWeights& w, const float* X, int32_t rows,
                          __nv_bfloat16* mix_out, cudaStream_t s) {
    Workspace& ws = *ctx_.ws;
    gr_front(X, rows, w.hc_norm.data, nullptr, w.down, s);
    dense(ws.r, rows, w.up, k::linear_gr_mix(mix_out, ws.Xn), s);
}

void Forward::lm_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("lm_head: too many rows");
    dense(mix, rows, ctx_.weights->lm_head(), k::linear_store_f32(logits), s);
}

void Forward::draft_head(const __nv_bfloat16* mix, int32_t rows, float* logits, cudaStream_t s) {
    if (rows > ctx_.ws->options.logit_rows) throw std::invalid_argument("draft_head: too many rows");
    if (!ctx_.weights->draft_head().codes) throw std::logic_error("draft_head: no draft vocabulary");
    dense(mix, rows, ctx_.weights->draft_head(), k::linear_store_f32(logits), s);
}

void Forward::ple(const StepIo& io, cudaStream_t s, const GrWeights* next_attn_gr,
                  bool* out_gr_prequantized) {
    Workspace& ws       = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    const bool prequant_e =
        (io.pass == Pass::Prefill) && !ctx_.dense_bf16 && (ctx_.fp8_path != k::Fp8LinearPath::A16) &&
        ((ctx_.fp8_path == k::Fp8LinearPath::A8) ||
         (io.T >= k::linear_fp8_a8_min_tokens(w.key.n, w.key.k) &&
          io.T >= k::linear_fp8_a8_min_tokens(w.value.n, w.value.k)));
    std::uint8_t* e_q_codes = nullptr;
    float* e_q_scales       = nullptr;
    if (prequant_e) {
        const std::size_t q_codes_bytes =
            ((std::size_t(io.T) * dims::kHidden + 255u) & ~std::size_t(255u));
        e_q_codes  = static_cast<std::uint8_t*>(ws.linear_ws);
        e_q_scales = reinterpret_cast<float*>(e_q_codes + q_codes_bytes);
    }
    if (ctx_.ple_device_table.data != nullptr) {
        k::ple_gather_dequant(ctx_.ple_device_table, io.tokens, io.T, io.ple_history_dev,
                              io.ple_prev1, io.ple_prev2, ws.E, s, e_q_codes, e_q_scales);
    } else {
        const uint8_t* rows = io.ple_rows ? io.ple_rows : ctx_.ple_rows;
        k::ple_dequant(rows, io.T, ctx_.ple_weight_scale, ws.E, s, e_q_codes, e_q_scales);
        if (io.ple_done) check(cudaEventRecord(io.ple_done, s), "ple_done record");
    }
    if (prequant_e) {
        k::linear_fp8(ws.E, io.T, fp8(w.key), k::linear_store_bf16(ws.K), ws.linear_ws,
                      ws.linear_ws_bytes, s, k::Fp8LinearPath::A8Prequantized);
        k::linear_fp8(ws.E, io.T, fp8(w.value), k::linear_store_bf16(ws.V), ws.linear_ws,
                      ws.linear_ws_bytes, s, k::Fp8LinearPath::A8Prequantized);
    } else {
        const cudaStream_t aux = fork_aux(io.pass, io.T, s);
        if (aux) {
            dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), aux);
        }
        dense(ws.E, io.T, w.key, k::linear_store_bf16(ws.K), s);
        if (aux) {
            join_aux(s);
        } else {
            dense(ws.E, io.T, w.value, k::linear_store_bf16(ws.V), s);
        }
    }
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data, w.conv.data};
    if (io.pass == Pass::Prefill && next_attn_gr != nullptr) {
        const bool quant_next =
            !ctx_.dense_bf16 && (ctx_.fp8_path != k::Fp8LinearPath::A16) &&
            ((ctx_.fp8_path == k::Fp8LinearPath::A8) ||
             (io.T >= k::linear_fp8_a8_min_tokens(next_attn_gr->down.n, next_attn_gr->down.k)));
        k::PleNextGrNormParams np{};
        np.hc_norm = next_attn_gr->hc_norm.data;
        np.inject  = next_attn_gr->inject.data;
        np.Xn      = ws.Xn;
        np.inj_out = ws.inj;
        if (quant_next) {
            const std::size_t q_codes_bytes =
                ((std::size_t(io.T) * dims::kStreamHidden + 255u) & ~std::size_t(255u));
            np.xn_q_codes  = static_cast<std::uint8_t*>(ws.linear_ws);
            np.xn_q_scales = reinterpret_cast<float*>(np.xn_q_codes + q_codes_bytes);
        }
        k::ple_mix_gr_norm(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(io.active_slot),
                           ws.c_record, io.T, np, ws.ple_ws, ws.ple_ws_bytes, s,
                           /*discard_k=*/true);
        if (out_gr_prequantized) *out_gr_prequantized = quant_next;
    } else {
        k::ple_mix(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state(io.active_slot), ws.c_record,
                   io.T, /*commit_state=*/io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s,
                   /*discard_k=*/io.pass == Pass::Prefill);
        if (out_gr_prequantized) *out_gr_prequantized = false;
    }
}

void Forward::gdn(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass,
                  const GrWeights* next_mlp_gr) {
    Workspace& ws          = *ctx_.ws;
    ModelState& st         = *ctx_.state;
    const GdnWeights& w    = ctx_.weights->layer(l).gdn;
    const int32_t gi       = dims::gdn_index(l);
    const int32_t T        = io.T;
    const int32_t tp       = ctx_.tp_size;
    const int32_t conv_c   = k::gdn_dims::conv_channels(tp);
    const int32_t qkvz_ld  = k::gdn_dims::qkvz_ld(tp);
    const cudaStream_t aux = fork_aux(io.pass, T, s);
    if (aux) {
        dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), aux);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, aux, tp);
    }
    dense(ws.mix, T, w.qkvz, k::linear_store_bf16(ws.qkvz), s);
    if (!aux) dense(ws.mix, T, w.ab, k::linear_store_f32(ws.ab), s);
    bool gdn_out_prequant = false;
    switch (io.pass) {
    case Pass::Prefill: {
        __nv_bfloat16* conv_dst = st.gdn_conv(gi, loop_pass, io.active_slot);
        float* rec_dst          = st.gdn_recurrent(gi, loop_pass, io.active_slot);
        const std::uint32_t tp2_slot = (tp == 2) ? tp2_ar_slot(l, /*is_mlp=*/false, T) : 0u;
        const bool tp2_half_proj =
            (tp == 2) && !ctx_.dense_bf16 && (T >= 512) &&
            (tp2_slot == 128u || tp2_slot == 129u);
        gdn_out_prequant = !tp2_half_proj && !ctx_.dense_bf16 &&
                           (ctx_.fp8_path != k::Fp8LinearPath::A16) && !proj_in_hook_ &&
                           ((T % k::gdn_dims::kChunk) == 0) &&
                           ((ctx_.fp8_path == k::Fp8LinearPath::A8) ||
                            (T >= k::linear_fp8_a8_min_tokens(w.out.n, w.out.k)));
        k::GdnPrefillFusedOut fout{};
        if (gdn_out_prequant) {
            const std::size_t q_codes_bytes =
                ((std::size_t(T) * std::size_t(w.out.k) + 255u) & ~std::size_t(255u));
            fout.q_codes  = static_cast<std::uint8_t*>(ws.linear_ws);
            fout.q_scales = reinterpret_cast<float*>(fout.q_codes + q_codes_bytes);
        } else {
            fout.normed_bf16 = ws.normed;
        }
        k::gdn_prefill_fused(ws.qkvz, w.conv.data, ws.ab, w.A_log.data, w.dt_bias.data,
                             w.norm.data, io.cold_start ? nullptr : conv_dst, conv_dst,
                             io.cold_start ? nullptr : rec_dst, rec_dst, fout, T, ws.conv_out,
                             ws.g, ws.beta, ws.core, ws.gdn_ws, ws.gdn_ws_bytes, s, tp);
        break;
    }
    case Pass::Decode:
        k::gdn_conv_decode(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, st.gdn_control(),
                           ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s, tp);
        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(loop_pass), gi,
                                st.gdn_control(), ws.core, s);
        break;
    case Pass::Verify:
        k::gdn_conv_record(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, st.gdn_control(),
                           st.gdn_records(loop_pass), T, ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, T, s, tp);
        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(loop_pass), gi,
                                st.gdn_control(), st.gdn_records(loop_pass), T, ws.core, s);
        break;
    }
    if (io.pass != Pass::Prefill) {
        k::gdn_out_norm(ws.core, ws.qkvz + conv_c, qkvz_ld, w.norm.data, ws.normed, T, s, tp);
    }
    if (proj_in_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "proj_in_hook gdn");
        proj_in_hook_(l, 0, ws.normed, dims::kGdnValueDim / tp, T);
    }
    const bool ablate_attn = ctx_.ablation && ctx_.ablation->dir_attn && ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> l) & 1ull));
    float* target_X = ws.X;
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0, std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "gdn ablate zero");
        target_X = ws.X_mtp;
    }
    if (tp == 1) {
        if (gdn_out_prequant) {
            k::linear_fp8(ws.normed, T, fp8(w.out), k::linear_gr_write(target_X, ws.inj),
                          ws.linear_ws, ws.linear_ws_bytes, s, k::Fp8LinearPath::A8Prequantized);
        } else {
            dense(ws.normed, T, w.out, k::linear_gr_write(target_X, ws.inj), s);
        }
    } else {
        const std::uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/false, T);
        if (gdn_out_prequant) {
            const auto h = ctx_.comm->device_handle();
            auto* tx_ptr = h.tx_buf_as<__nv_bfloat16>(slot);
            k::linear_fp8(ws.normed, T, fp8(w.out), k::linear_store_bf16(tx_ptr), ws.linear_ws,
                          ws.linear_ws_bytes, s, k::Fp8LinearPath::A8Prequantized);
            if (T > k::kGrNormDownMaxTokens && next_mlp_gr != nullptr && !ablate_attn) {
                const comm::GrNormNextParams np{next_mlp_gr->hc_norm.data, next_mlp_gr->inject.data,
                                                ws.Xn, ws.inj};
                comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj, target_X, T,
                                                         np);
            } else {
                comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, target_X, T);
            }
        } else {
            tp2_prefill_attn_proj_and_ar(slot, ws.normed, w.out, target_X, T, io.pass, next_mlp_gr,
                                         ablate_attn, s);
        }
    }
    if (ablate_attn) {
        step_ablate_delta_add(
            ws.X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_attn + l, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + l : nullptr);
    }
}

void Forward::qsa(const QsaWeights& w, int32_t cache, int32_t layer_idx, float* X, const StepIo& io,
                  cudaStream_t s, const GrWeights* next_mlp_gr) {
    Workspace& ws           = *ctx_.ws;
    const QsaLayerState& st = ctx_.state->qsa(cache);
    __nv_bfloat16* ring     = ctx_.state->indexer_ring_slot(cache, io.active_slot);
    const int32_t T         = io.T;
    const int32_t tp        = ctx_.tp_size;
    const int32_t max_blocks = io.pass == Pass::Prefill
                                   ? std::max<int32_t>(1, (io.last_position + 1) / 4)
                                   : ctx_.state->max_blocks();
    const cudaStream_t aux = fork_aux(io.pass, T, s);
    if (aux) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, ring,
                           st.block_keys, ws.q_idx, aux, io.block_table, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, aux, io.block_table);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.block_table, io.mrope_pos, io.mrope_ld,
                                  io.rope_delta_dev);
    if (aux) {
        join_aux(s);
    } else {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, ring,
                           st.block_keys, ws.q_idx, s, io.block_table, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
        k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, T, max_blocks, ws.score_ws,
                              ws.score_ws_bytes, ws.selected, ws.counts, s, io.block_table);
    }
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s, io.block_table);
    if (proj_in_hook_ && io.pass == Pass::Prefill && layer_idx >= 0) {
        check(cudaStreamSynchronize(s), "proj_in_hook qsa");
        proj_in_hook_(layer_idx, 0, ws.attn, dims::kQsaAttnOut / tp, T);
    }
    const bool ablate_attn = layer_idx >= 0 && ctx_.ablation && ctx_.ablation->dir_attn &&
                             ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> layer_idx) & 1ull));
    float* target_X = X;
    if (ablate_attn) {
        check(cudaMemsetAsync(ws.X_mtp, 0, std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "qsa ablate zero");
        target_X = ws.X_mtp;
    }
    if (tp == 1) {
        dense(ws.attn, T, w.o, k::linear_gr_write(target_X, ws.inj), s);
    } else {
        const std::uint32_t slot = tp2_ar_slot(layer_idx, /*is_mlp=*/false, T);
        tp2_prefill_attn_proj_and_ar(slot, ws.attn, w.o, target_X, T, io.pass, next_mlp_gr,
                                     ablate_attn, s);
    }
    if (ablate_attn) {
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_attn + std::size_t(layer_idx) * dims::kHidden,
            ctx_.ablation->w_attn + layer_idx, T, s,
            ctx_.ablation->dir2_attn ? ctx_.ablation->dir2_attn + std::size_t(layer_idx) * dims::kHidden : nullptr,
            ctx_.ablation->w2_attn ? ctx_.ablation->w2_attn + layer_idx : nullptr);
    }
}

void Forward::moe(const MoeWeights& w, int32_t l, float* X, const StepIo& io, cudaStream_t s,
                  const GrWeights* next_attn_gr) {
    Workspace& ws = *ctx_.ws;
    const int32_t T  = io.T;
    const int32_t tp = ctx_.tp_size;
    const bool mtp   = l < 0;
    const k::Nvfp4Experts& exp = mtp ? ctx_.weights->mtp().experts : ctx_.weights->layer(l).experts;
    const bool ablate_mlp =
        !mtp && ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
        (io.pass != Pass::Prefill || ((ctx_.ablation->mlp_mask >> l) & 1ull));
    float* target_X = X;
    if (ablate_mlp) {
        check(cudaMemsetAsync(ws.X_mtp, 0, std::size_t(T) * dims::kStreamHidden * sizeof(float), s),
              "moe ablate zero");
        target_X = ws.X_mtp;
    }
    dense(ws.mix, T, w.router, k::linear_store_f32(ws.router), s);
    const bool use_prefill_moe = (io.pass == Pass::Prefill) || (T > moe_decode_max_m());
    if (tp == 1) {
        if (use_prefill_moe) {
            const cudaStream_t aux =
                (proj_in_hook_ && io.pass == Pass::Prefill && !mtp) ? nullptr : fork_aux(io.pass, T, s);
            const cudaStream_t shared = aux ? aux : s;
            dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared);
            if (proj_in_hook_ && io.pass == Pass::Prefill && !mtp) {
                check(cudaStreamSynchronize(s), "proj_in_hook shared");
                proj_in_hook_(l, 1, ws.shared_h, dims::kSharedInter, T);
            }
            dense(ws.shared_h, T, w.shared_down,
                  k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterStride),
                  shared);
            k::MoeNextGrNorm next{};
            const k::MoeNextGrNorm* next_ptr = nullptr;
            if (io.pass == Pass::Prefill && next_attn_gr != nullptr && !ablate_mlp) {
                next.hc_norm = next_attn_gr->hc_norm.data;
                next.inject  = next_attn_gr->inject.data;
                next.Xn      = ws.Xn;
                next.inj_out = ws.inj;
                next_ptr     = &next;
            }
            if (aux) {
                k::moe_prefill_routed(ws.mix, ws.router, dims::kRouterStride, T, exp,
                                      ws.moe_prefill, s);
                join_aux(s);
                k::moe_prefill_combine(T, ws.y_shared, ws.inj, target_X, ws.moe_prefill, s,
                                       next_ptr);
            } else {
                k::moe_prefill(ws.mix, ws.router, dims::kRouterStride, T, exp, ws.y_shared, ws.inj,
                               target_X, ws.moe_prefill, s, next_ptr);
            }
        } else {
            const cudaStream_t aux    = fork_aux(io.pass, T, s);
            const cudaStream_t shared = aux ? aux : s;
            dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared);
            dense(ws.shared_h, T, w.shared_down,
                  k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterStride),
                  shared);
            k::moe_route_decode(ws.router, dims::kRouterStride, T, ws.moe_decode.idx,
                                ws.moe_decode.wts, s);
            k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, exp, ws.moe_decode.act, /*pdl=*/true, s);
            if (aux) join_aux(s);
            k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                       exp, ws.y_shared, ws.inj, target_X, /*pdl=*/!ablate_mlp, s);
        }
    } else {
        const std::uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/true, T);
        const auto h             = ctx_.comm->device_handle();
        auto* tx_ptr             = h.tx_buf_as<__nv_bfloat16>(slot);
        const bool use_striped_moe_combine =
            use_prefill_moe && (io.pass == Pass::Prefill) && !ctx_.dense_bf16 && !proj_in_hook_ &&
            (T >= 512) && (slot == 128u || slot == 129u);
        if (use_striped_moe_combine) {
            const char* ov_env = std::getenv("QWENGINE_PREFILL_OVERLAP_SHARED");
            const bool overlap_shared =
                (bg_fork_ != nullptr) && (ov_env == nullptr || std::strcmp(ov_env, "0") != 0);
            if (overlap_shared) {
                const cudaStream_t bg = fork_background(s);
                dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), bg);
                dense(ws.shared_h, T, w.shared_down,
                      k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts,
                                             dims::kRouterStride),
                      bg);
                check(cudaEventRecord(bg_join_, bg), "shared bg_join record");
                bg_pending_ = false;
                k::moe_prefill_routed(ws.mix, ws.router, dims::kRouterStride, T, exp,
                                      ws.moe_prefill, s);
                check(cudaStreamWaitEvent(s, bg_join_, 0), "shared bg_join wait");
            } else {
                dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), s);
                dense(ws.shared_h, T, w.shared_down,
                      k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts,
                                             dims::kRouterStride),
                      s);
                k::moe_prefill_routed(ws.mix, ws.router, dims::kRouterStride, T, exp,
                                      ws.moe_prefill, s);
            }
            // 2-half producer-overlapped MoE combine + batched RDMA signaling + 256-tok consume.
            constexpr std::uint32_t kRowBytes = dims::kHidden * sizeof(__nv_bfloat16);
            const int32_t stripe_T            = effective_prefill_stripe_t(T);
            const int32_t total_stripes       = (T + stripe_T - 1) / stripe_T;
            const int32_t half_stripes        = std::max<int32_t>(1, total_stripes / 2);
            const int32_t half_T              = half_stripes * stripe_T;
            const std::uint32_t tbase         = tp2_large_trailer_base(slot);
            std::uint32_t si                  = 0;
            for (int32_t t_off = 0; t_off < T; t_off += half_T) {
                const int32_t t_len      = std::min<int32_t>(half_T, T - t_off);
                const int32_t n_stripes  = (t_len + stripe_T - 1) / stripe_T;
                const int32_t last_s_len = t_len - (n_stripes - 1) * stripe_T;
                comm::launch_tp2_moe_combine_bf16_to_tx_stripe(
                    s, h, slot, ws.moe_prefill.down, ws.moe_prefill.wts, ws.y_shared, t_off, t_len);
                comm::launch_tp2_signal_stripes_range(
                    s, h, slot, static_cast<std::uint32_t>(t_off) * kRowBytes,
                    static_cast<std::uint32_t>(n_stripes),
                    static_cast<std::uint32_t>(stripe_T) * kRowBytes,
                    static_cast<std::uint32_t>(last_s_len) * kRowBytes, tbase + si);
                si += static_cast<std::uint32_t>(n_stripes);
            }
            const bool pipe_next = can_pipe_tp2_ar_gr(T, io.pass, slot, next_attn_gr, ablate_mlp);
            tp2_consume_ar_stripes(slot, target_X, T, stripe_T, next_attn_gr, pipe_next, ablate_mlp,
                                   s);
        } else {
            if (use_prefill_moe) {
                const cudaStream_t aux    = fork_aux(io.pass, T, s);
                const cudaStream_t shared = aux ? aux : s;
                dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared);
                dense(ws.shared_h, T, w.shared_down,
                      k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts,
                                             dims::kRouterStride),
                      shared);
                if (aux) {
                    k::moe_prefill_routed(ws.mix, ws.router, dims::kRouterStride, T, exp,
                                          ws.moe_prefill, s);
                    join_aux(s);
                    k::moe_prefill_combine(T, ws.y_shared, nullptr, nullptr, ws.moe_prefill, s,
                                           /*next_gr=*/nullptr, /*y_partial_out=*/tx_ptr);
                } else {
                    k::moe_prefill(ws.mix, ws.router, dims::kRouterStride, T, exp, ws.y_shared,
                                   nullptr, nullptr, ws.moe_prefill, s, /*next_gr=*/nullptr,
                                   /*y_partial_out=*/tx_ptr);
                }
            } else {
                const cudaStream_t aux    = fork_aux(io.pass, T, s);
                const cudaStream_t shared = aux ? aux : s;
                dense(ws.mix, T, w.shared_gate_up, k::linear_swiglu(ws.shared_h), shared);
                dense(ws.shared_h, T, w.shared_down,
                      k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts,
                                             dims::kRouterStride),
                      shared);
                k::moe_route_decode(ws.router, dims::kRouterStride, T, ws.moe_decode.idx,
                                    ws.moe_decode.wts, s);
                k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, exp, ws.moe_decode.act, /*pdl=*/true,
                                 s);
                if (aux) join_aux(s);
                k::moe_down_combine_decode_partial(ws.moe_decode.act, T, ws.moe_decode.idx,
                                                   ws.moe_decode.wts, exp, ws.y_shared, tx_ptr,
                                                   /*pdl=*/false, s);
            }
            if (T > k::kGrNormDownMaxTokens && next_attn_gr != nullptr && !ablate_mlp) {
                const comm::GrNormNextParams np{next_attn_gr->hc_norm.data,
                                                next_attn_gr->inject.data, ws.Xn, ws.inj};
                comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj, target_X, T,
                                                         np);
            } else {
                comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, target_X, T);
            }
        }
    }
    if (ablate_mlp) {
        step_ablate_delta_add(
            X, ws.X_mtp, ctx_.ablation->dir_mlp + std::size_t(l) * dims::kHidden,
            ctx_.ablation->w_mlp + l, T, s,
            ctx_.ablation->dir2_mlp ? ctx_.ablation->dir2_mlp + std::size_t(l) * dims::kHidden : nullptr,
            ctx_.ablation->w2_mlp ? ctx_.ablation->w2_mlp + l : nullptr);
    }
}

void Forward::layer(int32_t l, const StepIo& io, cudaStream_t s, int32_t loop_pass,
                    bool capture_dflash, bool skip_attn_gr_norm, const GrWeights* next_attn_gr,
                    bool skip_attn_gr_read) {
    Workspace& ws         = *ctx_.ws;
    const LayerWeights& L = ctx_.weights->layer(l);
    bool attn_gr_prequant = false;
    if (l == dims::kPleLayer && loop_pass == 0) {
        const bool fuse_ple_gr =
            (io.pass == Pass::Prefill) && !skip_attn_gr_read && !skip_attn_gr_norm && !gr_read_hook_;
        ple(io, s, fuse_ple_gr ? &L.attn_gr : nullptr, &attn_gr_prequant);
        if (fuse_ple_gr) skip_attn_gr_norm = true;
    }
    if (!skip_attn_gr_read) {
        gr_read(L.attn_gr, ws.X, io.T, s, skip_attn_gr_norm, attn_gr_prequant);
    }
    if (capture_dflash && ctx_.dflash && ctx_.dflash->loaded()) {
        const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
        if (tap_slot >= 0) {
            const int32_t row_off = std::max<int32_t>(0, io.T - ws.dflash_max_ctx_rows);
            k::dflash_capture_tap(ws.mix, io.T, row_off, tap_slot, ws.dflash_feat, s);
        }
    }
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook attn");
        gr_read_hook_(l, 0, io.T);
    }
    const bool ablate_attn = ctx_.ablation && ctx_.ablation->dir_attn && ctx_.ablation->w_attn &&
                             (io.pass != Pass::Prefill || ((ctx_.ablation->attn_mask >> l) & 1ull));
    const bool fuse_mlp_norm =
        (ctx_.tp_size == 2) && (io.T > k::kGrNormDownMaxTokens) && !ablate_attn;
    const GrWeights* next_mlp_gr = fuse_mlp_norm ? &L.mlp_gr : nullptr;
    const std::uint32_t attn_slot = tp2_ar_slot(l, /*is_mlp=*/false, io.T);
    const bool pipe_mlp = can_pipe_tp2_ar_gr(io.T, io.pass, attn_slot, next_mlp_gr, ablate_attn);
    if (L.qsa) {
        qsa(L.attn, ctx_.state->qsa_cache_index(l, loop_pass), l, ws.X, io, s, next_mlp_gr);
    } else {
        gdn(l, io, s, loop_pass, next_mlp_gr);
    }
    if (!pipe_mlp) {
        gr_read(L.mlp_gr, ws.X, io.T, s, /*skip_norm=*/fuse_mlp_norm);
    }
    if (gr_read_hook_ && io.pass == Pass::Prefill) {
        check(cudaStreamSynchronize(s), "gr_read_hook mlp");
        gr_read_hook_(l, 1, io.T);
    }
    moe(L.moe, l, ws.X, io, s, next_attn_gr);
}

void Forward::apply_loop_workspace_entry(int32_t pass_idx, int32_t T, cudaStream_t s) {
    Workspace& ws         = *ctx_.ws;
    const LoopWeights& lw = *ctx_.loop;
    const LoopConfig& lc  = lw.config();
    const auto& pw        = lw.entry_pass(pass_idx);
    k::loop_workspace_entry_prep(ws.loop_anchor, ws.loop_s_prev, lw.entry_norm_s_1p(),
                                 lw.entry_norm_a_1p(), pw.gs_tanh, lc.mul_ref_rms, T, ws.loop_cat,
                                 ws.X, s);
    dense(ws.loop_cat, T, lw.entry_a(), k::linear_store_bf16(ws.loop_mid), s);
    dense(ws.loop_mid, T, lw.entry_b(), k::linear_store_bf16(ws.loop_delta), s);
    k::loop_workspace_entry_finish(ws.loop_anchor, ws.X, ws.loop_delta, pw.gm_eff,
                                   lc.delta_rms_match, T, ws.X, s);
}

void Forward::apply_loop_mixer(const LoopMixerLayerWeights& m, int32_t pass_idx, int32_t T,
                               cudaStream_t s) {
    Workspace& ws        = *ctx_.ws;
    const LoopConfig& lc = ctx_.loop->config();
    const auto& pw       = m.passes.at(std::size_t(pass_idx - 1));
    k::loop_mixer_norm(ws.loop_s_prev, m.norm_1p, T, ws.loop_cat, s);
    dense(ws.loop_cat, T, m.mix_a, k::linear_store_bf16(ws.loop_mid), s);
    dense(ws.loop_mid, T, m.mix_b, k::linear_store_bf16(ws.loop_delta), s);
    k::loop_mixer_finish(ws.X, ws.loop_delta, pw.one_plus_dkappa_eff, pw.gamma_eff,
                         lc.delta_rms_match, T, s);
}

void Forward::all_layers(const StepIo& io, cudaStream_t s,
                         const std::function<void(int32_t)>& after_layer) {
    const ResolvedStepLoop rl = resolve_step_loop(
        ctx_.loop, io.loop_depth, io.loop_cd_omega, io.loop_cd_ref_first, io.loop_cd_omega_dev);
    bool have_attn_norm = false;
    bool have_attn_read = false;

    auto run_layer = [&](int32_t l, int32_t loop_pass, bool capture_dflash, bool allow_fuse_next,
                         bool emit_after) {
        const bool ablate_mlp =
            ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
            (io.pass != Pass::Prefill || ((ctx_.ablation->mlp_mask >> l) & 1ull));
        const bool tp_can_fuse =
            (ctx_.tp_size == 2) || (ctx_.tp_size == 1 && io.pass == Pass::Prefill);
        const bool fuse_next = allow_fuse_next && tp_can_fuse && !after_layer && !gr_read_hook_ &&
                               !ablate_mlp && io.T > k::kGrNormDownMaxTokens &&
                               (l + 1 < dims::kLayers) && (l + 1 != dims::kPleLayer);
        const GrWeights* next_gr = fuse_next ? &ctx_.weights->layer(l + 1).attn_gr : nullptr;
        const std::uint32_t mlp_slot = tp2_ar_slot(l, /*is_mlp=*/true, io.T);
        const bool pipe_next = can_pipe_tp2_ar_gr(io.T, io.pass, mlp_slot, next_gr, ablate_mlp);
        layer(l, io, s, loop_pass, capture_dflash, have_attn_norm, next_gr, have_attn_read);
        have_attn_norm = fuse_next && !pipe_next;
        have_attn_read = pipe_next;
        if (emit_after && io.near_done != nullptr && l == dims::kLayers - 4) {
            check(cudaEventRecord(io.near_done, s), "near_done record");
        }
        if (emit_after && after_layer) after_layer(l);
    };

    if (rl.passes <= 1) {
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            run_layer(l, /*loop_pass=*/0, /*capture_dflash=*/io.capture_dflash,
                      /*allow_fuse_next=*/true, /*emit_after=*/true);
        }
        return;
    }

    Workspace& ws             = *ctx_.ws;
    const LoopWeights& lw     = *ctx_.loop;
    const LoopConfig& lc      = lw.config();
    const int32_t cs          = lc.core_start;
    const int32_t ce          = lc.core_end;
    const int32_t P           = rl.passes;
    const std::size_t x_bytes = std::size_t(io.T) * dims::kStreamHidden * sizeof(float);

    for (int32_t l = 0; l < cs; ++l) {
        run_layer(l, /*loop_pass=*/0, /*capture_dflash=*/io.capture_dflash,
                  /*allow_fuse_next=*/(l + 1 < cs), /*emit_after=*/true);
    }

    check(cudaMemcpyAsync(ws.loop_anchor, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "loop save anchor");

    have_attn_norm = false;
    have_attn_read = false;
    for (int32_t l = cs; l < ce; ++l) {
        run_layer(l, /*loop_pass=*/0, /*capture_dflash=*/false, /*allow_fuse_next=*/(l + 1 < ce),
                  /*emit_after=*/false);
    }
    check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "loop save s_prev 0");
    if (rl.do_cd && rl.ref_first && P > 2) {
        check(cudaMemcpyAsync(ws.loop_s_ref, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
              "loop save s_ref 0");
    }

    for (int32_t p = 1; p < P; ++p) {
        const bool last_pass = (p + 1 == P);
        apply_loop_workspace_entry(p, io.T, s);
        have_attn_norm = false;
        have_attn_read = false;
        for (int32_t l = cs; l < ce; ++l) {
            if (const LoopMixerLayerWeights* m = lw.mixer_for_layer(l)) {
                apply_loop_mixer(*m, p, io.T, s);
            }
            const bool allow_next = (l + 1 < ce) && (lw.mixer_for_layer(l + 1) == nullptr);
            run_layer(l, p, /*capture_dflash=*/(last_pass && io.capture_dflash), allow_next,
                      /*emit_after=*/last_pass);
        }
        if (!last_pass) {
            check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
                  "loop save s_prev");
        }
    }

    if (rl.do_cd) {
        const float* s_ref = (rl.ref_first && P > 2) ? ws.loop_s_ref : ws.loop_s_prev;
        k::loop_cd_hidden(ws.X, s_ref, rl.cd_omega, lc.loop_cd_rms_global, io.T, s,
                          io.loop_cd_omega_dev);
    }

    have_attn_norm = false;
    have_attn_read = false;
    for (int32_t l = ce; l < dims::kLayers; ++l) {
        run_layer(l, /*loop_pass=*/0, /*capture_dflash=*/io.capture_dflash,
                  /*allow_fuse_next=*/(l + 1 < dims::kLayers), /*emit_after=*/true);
    }
}

void Forward::batched_ple(const BatchStepIo& bio, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    const int32_t M     = bio.B * bio.T_per_seq;
    if (ctx_.ple_device_table.data != nullptr) {
        k::ple_gather_dequant_batched(ctx_.ple_device_table, bio.tokens, bio.B, bio.T_per_seq,
                                      bio.ple_history_dev, ws.E, s, bio.active_slots);
    } else {
        const uint8_t* rows = bio.ple_rows ? bio.ple_rows : ctx_.ple_rows;
        k::ple_dequant(rows, M, ctx_.ple_weight_scale, ws.E, s);
    }
    const Pass pass        = bio.is_verify ? Pass::Verify : Pass::Decode;
    const cudaStream_t aux = fork_aux(pass, M, s);
    if (aux) {
        dense(ws.E, M, w.value, k::linear_store_bf16(ws.V), aux);
    }
    dense(ws.E, M, w.key, k::linear_store_bf16(ws.K), s);
    if (aux) {
        join_aux(s);
    } else {
        dense(ws.E, M, w.value, k::linear_store_bf16(ws.V), s);
    }
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data, w.conv.data};
    k::ple_mix_batched(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state_pool(), ws.c_record,
                       bio.active_slots, bio.B, bio.T_per_seq, /*commit_state=*/!bio.is_verify,
                       ws.ple_ws, ws.ple_ws_bytes, s);
}

void Forward::batched_gdn(int32_t l, const BatchStepIo& bio, cudaStream_t s, int32_t loop_pass,
                          const GrWeights* next_mlp_gr) {
    Workspace& ws          = *ctx_.ws;
    ModelState& st         = *ctx_.state;
    const GdnWeights& w    = ctx_.weights->layer(l).gdn;
    const int32_t gi       = dims::gdn_index(l);
    const int32_t M        = bio.B * bio.T_per_seq;
    const int32_t tp       = ctx_.tp_size;
    const int32_t conv_c   = k::gdn_dims::conv_channels(tp);
    const int32_t qkvz_ld  = k::gdn_dims::qkvz_ld(tp);
    const Pass pass        = bio.is_verify ? Pass::Verify : Pass::Decode;
    const cudaStream_t aux = fork_aux(pass, M, s);
    if (aux) {
        dense(ws.mix, M, w.ab, k::linear_store_f32(ws.ab), aux);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, M, aux, tp);
    }
    dense(ws.mix, M, w.qkvz, k::linear_store_bf16(ws.qkvz), s);
    if (!aux) dense(ws.mix, M, w.ab, k::linear_store_f32(ws.ab), s);
    if (bio.is_verify) {
        k::gdn_conv_record_batched(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, bio.B,
                                   bio.T_per_seq, bio.active_slots, st.gdn_records(loop_pass),
                                   ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, M, s, tp);
        k::gdn_recurrent_record_batched(ws.conv_out, ws.g, ws.beta, st.gdn_pool(loop_pass), gi,
                                        bio.B, bio.T_per_seq, bio.active_slots,
                                        st.gdn_records(loop_pass), ws.core, s);
    } else {
        k::gdn_conv_decode_batched(ws.qkvz, w.conv.data, st.gdn_pool(loop_pass), gi, bio.B,
                                   bio.active_slots, ws.conv_out, s);
        if (aux) join_aux(s);
        else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, M, s, tp);
        k::gdn_recurrent_decode_batched(ws.conv_out, ws.g, ws.beta, st.gdn_pool(loop_pass), gi,
                                        bio.B, bio.active_slots, ws.core, s);
    }
    k::gdn_out_norm(ws.core, ws.qkvz + conv_c, qkvz_ld, w.norm.data, ws.normed, M, s, tp);
    if (tp == 1) {
        dense(ws.normed, M, w.out, k::linear_gr_write(ws.X, ws.inj), s);
    } else {
        const std::uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/false, M);
        const auto h             = ctx_.comm->device_handle();
        auto* tx_ptr             = h.tx_buf_as<__nv_bfloat16>(slot);
        dense(ws.normed, M, w.out, k::linear_store_bf16(tx_ptr), s);
        if (M > k::kGrNormDownMaxTokens && next_mlp_gr != nullptr) {
            const comm::GrNormNextParams np{next_mlp_gr->hc_norm.data, next_mlp_gr->inject.data,
                                            ws.Xn, ws.inj};
            comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj, ws.X, M, np);
        } else {
            comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, ws.X, M);
        }
    }
}

void Forward::batched_qsa(int32_t l, const BatchStepIo& bio, cudaStream_t s, int32_t loop_pass,
                          const GrWeights* next_mlp_gr) {
    Workspace& ws           = *ctx_.ws;
    const QsaWeights& w     = ctx_.weights->layer(l).attn;
    const int32_t cache     = ctx_.state->qsa_cache_index(l, loop_pass);
    const QsaLayerState& st = ctx_.state->qsa(cache);
    __nv_bfloat16* rings    = ctx_.state->indexer_rings(cache);
    const int32_t M         = bio.B * bio.T_per_seq;
    const int32_t tp        = ctx_.tp_size;
    const int32_t max_blk   = ctx_.state->max_blocks();
    const Pass pass         = bio.is_verify ? Pass::Verify : Pass::Decode;
    const cudaStream_t aux  = fork_aux(pass, M, s);
    if (aux) {
        dense(ws.mix, M, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        k::indexer_prepare_batched(ws.idx, bio.positions, bio.active_slots, bio.block_tables,
                                   bio.max_pages_per_seq, bio.B, bio.T_per_seq, w.idx_q_norm.data,
                                   w.idx_k_norm.data, rings, st.block_keys, ws.q_idx, aux,
                                   bio.rope_deltas);
        k::indexer_score_topk_batched(ws.q_idx, st.block_keys, bio.positions, bio.block_tables,
                                      bio.max_pages_per_seq, bio.B, bio.T_per_seq, max_blk,
                                      ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, aux);
    }
    dense(ws.mix, M, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux) dense(ws.mix, M, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append_batched(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data,
                                          bio.positions, bio.block_tables, bio.max_pages_per_seq,
                                          bio.B, bio.T_per_seq, ws.q, ws.k, s, bio.rope_deltas);
    if (aux) {
        join_aux(s);
    } else {
        k::indexer_prepare_batched(ws.idx, bio.positions, bio.active_slots, bio.block_tables,
                                   bio.max_pages_per_seq, bio.B, bio.T_per_seq, w.idx_q_norm.data,
                                   w.idx_k_norm.data, rings, st.block_keys, ws.q_idx, s,
                                   bio.rope_deltas);
        k::indexer_score_topk_batched(ws.q_idx, st.block_keys, bio.positions, bio.block_tables,
                                      bio.max_pages_per_seq, bio.B, bio.T_per_seq, max_blk,
                                      ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s);
    }
    k::qsa_attention_batched(st.kv, ws.q, ws.qkv, bio.positions, ws.selected, ws.counts,
                             bio.block_tables, bio.max_pages_per_seq, bio.B, bio.T_per_seq,
                             ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
    if (tp == 1) {
        dense(ws.attn, M, w.o, k::linear_gr_write(ws.X, ws.inj), s);
    } else {
        const std::uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/false, M);
        const auto h             = ctx_.comm->device_handle();
        auto* tx_ptr             = h.tx_buf_as<__nv_bfloat16>(slot);
        dense(ws.attn, M, w.o, k::linear_store_bf16(tx_ptr), s);
        if (M > k::kGrNormDownMaxTokens && next_mlp_gr != nullptr) {
            const comm::GrNormNextParams np{next_mlp_gr->hc_norm.data, next_mlp_gr->inject.data,
                                            ws.Xn, ws.inj};
            comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj, ws.X, M, np);
        } else {
            comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, ws.X, M);
        }
    }
}

void Forward::batched_step(const BatchStepIo& bio, cudaStream_t s) {
    Workspace& ws   = *ctx_.ws;
    const int32_t M = bio.B * bio.T_per_seq;
    if (M <= 0) return;
    k::embed_gather(ctx_.weights->embedding().device, bio.tokens, M, ws.X, nullptr, s);

    StepIo moe_io;
    moe_io.T    = M;
    moe_io.pass = bio.is_verify ? Pass::Verify : Pass::Decode;

    const ResolvedStepLoop rl = resolve_step_loop(
        ctx_.loop, bio.loop_depth, bio.loop_cd_omega, bio.loop_cd_ref_first, bio.loop_cd_omega_dev);
    const bool has_mlp_ablation =
        ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp;
    const bool fuse_tp2_norm = (ctx_.tp_size == 2) && (M > k::kGrNormDownMaxTokens);
    bool have_attn_norm      = false;

    auto run_batched_layer = [&](int32_t l, int32_t loop_pass, bool capture_dflash,
                                 bool allow_fuse_next) {
        const LayerWeights& L = ctx_.weights->layer(l);
        if (l == dims::kPleLayer && loop_pass == 0) batched_ple(bio, s);
        gr_read(L.attn_gr, ws.X, M, s, /*skip_norm=*/have_attn_norm);
        if (capture_dflash && ctx_.dflash && ctx_.dflash->loaded()) {
            const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
            if (tap_slot >= 0) {
                k::dflash_capture_tap(ws.mix, M, 0, tap_slot, ws.dflash_feat, s);
            }
        }
        const GrWeights* next_mlp_gr = fuse_tp2_norm ? &L.mlp_gr : nullptr;
        if (L.qsa) {
            batched_qsa(l, bio, s, loop_pass, next_mlp_gr);
        } else {
            batched_gdn(l, bio, s, loop_pass, next_mlp_gr);
        }
        gr_read(L.mlp_gr, ws.X, M, s, /*skip_norm=*/fuse_tp2_norm);
        const bool fuse_next_attn =
            allow_fuse_next && fuse_tp2_norm && !has_mlp_ablation && (l + 1 < dims::kLayers) &&
            (l + 1 != dims::kPleLayer);
        const GrWeights* next_attn_gr =
            fuse_next_attn ? &ctx_.weights->layer(l + 1).attn_gr : nullptr;
        moe(L.moe, l, ws.X, moe_io, s, next_attn_gr);
        have_attn_norm = fuse_next_attn;
    };

    if (rl.passes <= 1) {
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            run_batched_layer(l, /*loop_pass=*/0, bio.capture_dflash, /*allow_fuse_next=*/true);
        }
    } else {
        const LoopWeights& lw     = *ctx_.loop;
        const LoopConfig& lc      = lw.config();
        const int32_t cs          = lc.core_start;
        const int32_t ce          = lc.core_end;
        const int32_t P           = rl.passes;
        const std::size_t x_bytes = std::size_t(M) * dims::kStreamHidden * sizeof(float);

        for (int32_t l = 0; l < cs; ++l) {
            run_batched_layer(l, /*loop_pass=*/0, bio.capture_dflash,
                              /*allow_fuse_next=*/(l + 1 < cs));
        }

        check(cudaMemcpyAsync(ws.loop_anchor, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
              "batched loop save anchor");

        have_attn_norm = false;
        for (int32_t l = cs; l < ce; ++l) {
            run_batched_layer(l, /*loop_pass=*/0, /*capture_dflash=*/false,
                              /*allow_fuse_next=*/(l + 1 < ce));
        }
        check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
              "batched loop save s_prev 0");
        if (rl.do_cd && rl.ref_first && P > 2) {
            check(cudaMemcpyAsync(ws.loop_s_ref, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
                  "batched loop save s_ref 0");
        }

        for (int32_t p = 1; p < P; ++p) {
            const bool last_pass = (p + 1 == P);
            apply_loop_workspace_entry(p, M, s);
            have_attn_norm = false;
            for (int32_t l = cs; l < ce; ++l) {
                if (const LoopMixerLayerWeights* m = lw.mixer_for_layer(l)) {
                    apply_loop_mixer(*m, p, M, s);
                }
                const bool allow_next = (l + 1 < ce) && (lw.mixer_for_layer(l + 1) == nullptr);
                run_batched_layer(l, p, bio.capture_dflash && last_pass, allow_next);
            }
            if (!last_pass) {
                check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
                      "batched loop save s_prev");
            }
        }

        if (rl.do_cd) {
            const float* s_ref = (rl.ref_first && P > 2) ? ws.loop_s_ref : ws.loop_s_prev;
            k::loop_cd_hidden(ws.X, s_ref, rl.cd_omega, lc.loop_cd_rms_global, M, s,
                              bio.loop_cd_omega_dev);
        }

        have_attn_norm = false;
        for (int32_t l = ce; l < dims::kLayers; ++l) {
            run_batched_layer(l, /*loop_pass=*/0, bio.capture_dflash,
                              /*allow_fuse_next=*/(l + 1 < dims::kLayers));
        }
    }
    final_mixer(ctx_.weights->mixer(), ws.X, M, ws.mix, s);
    lm_head(ws.mix, M, ws.logits, s);
}

void Forward::packed_prefill(const PackedPrefillIo& pio, cudaStream_t s) {
    if (pio.num_seqs <= 0 || pio.M_total <= 0) return;
    Workspace& ws    = *ctx_.ws;
    ModelState& st   = *ctx_.state;
    const int32_t M  = pio.M_total;
    const int32_t tp = ctx_.tp_size;

    k::embed_gather(ctx_.weights->embedding().device, pio.tokens, M, ws.X, nullptr, s);

    const int32_t qidx_stride = dims::kIndexerHeads * dims::kIndexerHeadDim;
    const int32_t qkvz_ld     = k::gdn_dims::qkvz_ld(tp);
    const int32_t conv_c      = k::gdn_dims::conv_channels(tp);

    const bool do_capture_dflash =
        pio.capture_dflash && ctx_.dflash && ctx_.dflash->loaded() && (M <= ws.dflash_max_ctx_rows);
    const bool fuse_mlp_norm = (tp == 2) && (M > k::kGrNormDownMaxTokens);

    k::PlePackedSeqTable ple_tbl{};
    k::QsaPackedSeqTable qsa_tbl{};
    k::GdnPackedSeqTable gdn_tbl{};
    ple_tbl.num_seqs = pio.num_seqs;
    qsa_tbl.num_seqs = pio.num_seqs;
    gdn_tbl.num_seqs = pio.num_seqs;
    bool all_qsa_dense = true;
    for (int32_t si = 0; si < pio.num_seqs; ++si) {
        const auto& seq = pio.seqs[si];
        ple_tbl.seqs[si] = k::PlePackedSeqDesc{seq.offset, seq.length, seq.active_slot,
                                               seq.ple_prev1, seq.ple_prev2, seq.cold_start ? 1 : 0};
        qsa_tbl.seqs[si] = k::QsaPackedSeqDesc{seq.offset, seq.length, seq.start_pos,
                                               seq.active_slot, seq.block_table};
        gdn_tbl.seqs[si] = k::GdnPackedSeqDesc{seq.offset, seq.length, seq.active_slot,
                                               seq.cold_start ? 1 : 0};
        if (seq.start_pos + seq.length > 2051) all_qsa_dense = false;
    }

    StepIo moe_io;
    moe_io.T    = M;
    moe_io.pass = Pass::Prefill;

    const ResolvedStepLoop rl = resolve_step_loop(
        ctx_.loop, pio.loop_depth, pio.loop_cd_omega, pio.loop_cd_ref_first, nullptr);

    bool have_attn_norm = false;
    bool have_attn_read = false;

    auto run_packed_layer = [&](int32_t l, int32_t loop_pass, bool capture_dflash,
                                bool allow_fuse_next) {
        const LayerWeights& L = ctx_.weights->layer(l);
        if (l == dims::kPleLayer && loop_pass == 0) {
            const PleWeights& pw = ctx_.weights->ple();
            if (ctx_.ple_device_table.data != nullptr) {
                k::ple_gather_dequant_packed(ctx_.ple_device_table, pio.tokens, ple_tbl, ws.E, s);
            } else {
                const uint8_t* rows = pio.ple_rows ? pio.ple_rows : ctx_.ple_rows;
                k::ple_dequant(rows, M, ctx_.ple_weight_scale, ws.E, s);
                if (pio.ple_done) check(cudaEventRecord(pio.ple_done, s), "packed ple_done record");
            }
            dense(ws.E, M, pw.key, k::linear_store_bf16(ws.K), s);
            dense(ws.E, M, pw.value, k::linear_store_bf16(ws.V), s);
            const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data,
                                      pw.conv.data};
            k::ple_mix_packed(ws.X, ws.K, ws.V, mw, st.ple_conv_state_pool(), ws.c_record, ple_tbl,
                              ws.ple_ws, ws.ple_ws_bytes, s);
        }

        if (!have_attn_read) {
            gr_read(L.attn_gr, ws.X, M, s, /*skip_norm=*/have_attn_norm);
        }

        if (capture_dflash) {
            const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
            if (tap_slot >= 0) {
                k::dflash_capture_tap(ws.mix, M, /*row_offset=*/0, tap_slot, ws.dflash_feat, s);
            }
        }

        const std::uint32_t attn_slot = tp2_ar_slot(l, /*is_mlp=*/false, M);
        const GrWeights* next_mlp_gr  = fuse_mlp_norm ? &L.mlp_gr : nullptr;
        const bool pipe_mlp =
            (tp == 2) && can_pipe_tp2_ar_gr(M, Pass::Prefill, attn_slot, next_mlp_gr, false);
        if (L.qsa) {
            const QsaWeights& qw    = L.attn;
            const int32_t cache     = st.qsa_cache_index(l, loop_pass);
            const QsaLayerState& qs = st.qsa(cache);
            dense(ws.mix, M, qw.qkv, k::linear_store_bf16(ws.qkv), s);
            dense(ws.mix, M, qw.idx_qk, k::linear_store_bf16(ws.idx), s);
            k::qsa_qk_norm_rope_kv_append_packed(qs.kv, ws.qkv, qw.q_norm.data, qw.k_norm.data,
                                                 pio.positions, qsa_tbl, ws.q, ws.k, s);
            k::indexer_prepare_packed(ws.idx, pio.positions, qsa_tbl, qw.idx_q_norm.data,
                                      qw.idx_k_norm.data, st.indexer_rings(cache), qs.block_keys,
                                      ws.q_idx, s);
            if (!all_qsa_dense) {
                for (int32_t si = 0; si < pio.num_seqs; ++si) {
                    const auto& seq = pio.seqs[si];
                    if (seq.start_pos + seq.length <= 2051) continue;
                    const std::size_t off   = std::size_t(seq.offset);
                    const int32_t Tk        = seq.length;
                    const int32_t max_blk_k = std::max<int32_t>(1, (seq.start_pos + Tk) / 4);
                    k::indexer_score_topk(ws.q_idx + off * qidx_stride, qs.block_keys,
                                          pio.positions + off, Tk, max_blk_k, ws.score_ws,
                                          ws.score_ws_bytes,
                                          ws.selected + off * dims::kIndexerTopBlocks,
                                          ws.counts + off, s, seq.block_table);
                }
            }
            k::qsa_attention_packed(qs.kv, ws.q, ws.qkv, pio.positions,
                                    all_qsa_dense ? nullptr : ws.selected,
                                    all_qsa_dense ? nullptr : ws.counts, qsa_tbl, ws.attn_ws,
                                    ws.attn_ws_bytes, ws.attn, s);
            if (tp == 1) {
                dense(ws.attn, M, qw.o, k::linear_gr_write(ws.X, ws.inj), s);
            } else {
                tp2_prefill_attn_proj_and_ar(attn_slot, ws.attn, qw.o, ws.X, M, Pass::Prefill,
                                             next_mlp_gr, /*ablate=*/false, s);
            }
        } else {
            const GdnWeights& gw = L.gdn;
            const int32_t gi     = dims::gdn_index(l);
            dense(ws.mix, M, gw.qkvz, k::linear_store_bf16(ws.qkvz), s);
            dense(ws.mix, M, gw.ab, k::linear_store_f32(ws.ab), s);
            k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, M, s, tp);
            k::gdn_conv_prefill_packed(ws.qkvz, gw.conv.data, st.gdn_pool(loop_pass), gi, gdn_tbl,
                                       ws.conv_out, s);
            k::gdn_prefill_packed(ws.conv_out, ws.g, ws.beta, st.gdn_pool(loop_pass), gi, gdn_tbl,
                                  ws.core, ws.gdn_ws, ws.gdn_ws_bytes, s);
            k::gdn_out_norm(ws.core, ws.qkvz + conv_c, qkvz_ld, gw.norm.data, ws.normed, M, s, tp);
            if (tp == 1) {
                dense(ws.normed, M, gw.out, k::linear_gr_write(ws.X, ws.inj), s);
            } else {
                tp2_prefill_attn_proj_and_ar(attn_slot, ws.normed, gw.out, ws.X, M, Pass::Prefill,
                                             next_mlp_gr, /*ablate=*/false, s);
            }
        }

        if (!pipe_mlp) {
            gr_read(L.mlp_gr, ws.X, M, s, /*skip_norm=*/fuse_mlp_norm);
        }

        const bool ablate_mlp =
            ctx_.ablation && ctx_.ablation->dir_mlp && ctx_.ablation->w_mlp &&
            ((ctx_.ablation->mlp_mask >> l) & 1ull);
        const bool fuse_next_attn =
            allow_fuse_next && !ablate_mlp && (M > k::kGrNormDownMaxTokens) &&
            (l + 1 < dims::kLayers) && (l + 1 != dims::kPleLayer);
        const GrWeights* next_attn_gr =
            fuse_next_attn ? &ctx_.weights->layer(l + 1).attn_gr : nullptr;
        const std::uint32_t mlp_slot = tp2_ar_slot(l, /*is_mlp=*/true, M);
        const bool pipe_next =
            can_pipe_tp2_ar_gr(M, Pass::Prefill, mlp_slot, next_attn_gr, ablate_mlp);
        moe(L.moe, l, ws.X, moe_io, s, next_attn_gr);
        have_attn_norm = fuse_next_attn && !pipe_next;
        have_attn_read = pipe_next;
    };

    if (rl.passes <= 1) {
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            run_packed_layer(l, /*loop_pass=*/0, do_capture_dflash, /*allow_fuse_next=*/true);
        }
        return;
    }

    const LoopWeights& lw     = *ctx_.loop;
    const LoopConfig& lc      = lw.config();
    const int32_t cs          = lc.core_start;
    const int32_t ce          = lc.core_end;
    const int32_t P           = rl.passes;
    const std::size_t x_bytes = std::size_t(M) * dims::kStreamHidden * sizeof(float);

    for (int32_t l = 0; l < cs; ++l) {
        run_packed_layer(l, /*loop_pass=*/0, do_capture_dflash, /*allow_fuse_next=*/(l + 1 < cs));
    }

    check(cudaMemcpyAsync(ws.loop_anchor, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "packed loop save anchor");

    have_attn_norm = false;
    have_attn_read = false;
    for (int32_t l = cs; l < ce; ++l) {
        run_packed_layer(l, /*loop_pass=*/0, /*capture_dflash=*/false,
                         /*allow_fuse_next=*/(l + 1 < ce));
    }
    check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
          "packed loop save s_prev 0");
    if (rl.do_cd && rl.ref_first && P > 2) {
        check(cudaMemcpyAsync(ws.loop_s_ref, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
              "packed loop save s_ref 0");
    }

    for (int32_t p = 1; p < P; ++p) {
        const bool last_pass = (p + 1 == P);
        apply_loop_workspace_entry(p, M, s);
        have_attn_norm = false;
        have_attn_read = false;
        for (int32_t l = cs; l < ce; ++l) {
            if (const LoopMixerLayerWeights* m = lw.mixer_for_layer(l)) {
                apply_loop_mixer(*m, p, M, s);
            }
            const bool allow_next = (l + 1 < ce) && (lw.mixer_for_layer(l + 1) == nullptr);
            run_packed_layer(l, p, do_capture_dflash && last_pass, allow_next);
        }
        if (!last_pass) {
            check(cudaMemcpyAsync(ws.loop_s_prev, ws.X, x_bytes, cudaMemcpyDeviceToDevice, s),
                  "packed loop save s_prev");
        }
    }

    if (rl.do_cd) {
        const float* s_ref = (rl.ref_first && P > 2) ? ws.loop_s_ref : ws.loop_s_prev;
        k::loop_cd_hidden(ws.X, s_ref, rl.cd_omega, lc.loop_cd_rms_global, M, s);
    }

    have_attn_norm = false;
    have_attn_read = false;
    for (int32_t l = ce; l < dims::kLayers; ++l) {
        run_packed_layer(l, /*loop_pass=*/0, do_capture_dflash,
                         /*allow_fuse_next=*/(l + 1 < dims::kLayers));
    }
}

void Forward::packed_dflash_context_materialize(const PackedPrefillIo& pio, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("packed_dflash_context_materialize: DFlash2 is not loaded");
    }
    Workspace& ws = *ctx_.ws;
    if (pio.num_seqs <= 0 || pio.M_total <= 0 || pio.M_total > ws.dflash_max_ctx_rows) return;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t M         = pio.M_total;

    k::DflashPackedSeqTable df_tbl{};
    df_tbl.num_seqs = pio.num_seqs;
    for (int32_t si = 0; si < pio.num_seqs; ++si) {
        const auto& seq = pio.seqs[si];
        df_tbl.seqs[si] =
            k::DflashPackedSeqDesc{seq.offset, seq.length, seq.start_pos, seq.active_slot};
    }

    dense(ws.dflash_feat, M, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), M, cfg.rms_norm_eps, ws.dflash_ctx, s);
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, M, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write_packed(ws.dflash_ctx_kv, L.k_norm, df_tbl,
                                          k::kDflashRingCapacity, cfg.rms_norm_eps,
                                          st.dflash_k_ring_pool(l), st.dflash_v_ring_pool(l), s);
    }
}

void Forward::mtp_layer_kv_prep(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io.pass, T, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    const QsaWeights& w     = m.attn;
    const cudaStream_t aux2 = fork_aux(io.pass, T, s);
    if (aux2) {
        dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), aux2);
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, aux2, io.block_table, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
    }
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux2) dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.block_table, io.mrope_pos, io.mrope_ld,
                                  io.rope_delta_dev);
    if (aux2) {
        join_aux(s);
    } else {
        k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                           st.block_keys, ws.q_idx, s, io.block_table, io.mrope_pos, io.mrope_ld,
                           io.rope_delta_dev);
    }
}

void Forward::mtp_layer_finish_single(float* x_inout, const StepIo& io, cudaStream_t s) {
    Workspace& ws            = *ctx_.ws;
    const MtpWeights& m      = ctx_.weights->mtp();
    const QsaLayerState& st  = ctx_.state->qsa(kMtpCache);
    const QsaWeights& w      = m.attn;
    const int32_t max_blocks = ctx_.state->max_blocks();
    k::indexer_score_topk(ws.q_idx, st.block_keys, io.positions, 1, max_blocks, ws.score_ws,
                          ws.score_ws_bytes, ws.selected, ws.counts, s, io.block_table);
    k::qsa_attention(st.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, 1, ws.attn_ws,
                     ws.attn_ws_bytes, ws.attn, s, io.block_table);
    dense(ws.attn, 1, w.o, k::linear_gr_write(x_inout, ws.inj), s);
    gr_read(m.mlp_gr, x_inout, 1, s);
    moe(m.moe, -1, x_inout, io, s);
}

void Forward::mtp_layer(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const MtpWeights& m = ctx_.weights->mtp();
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T        = io.T;
    const cudaStream_t aux = fork_aux(io.pass, T, s);
    if (aux) {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, aux);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, aux);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), aux);
    }
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    if (aux) {
        join_aux(s);
    } else {
        k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
        k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
        dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    }
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    qsa(m.attn, kMtpCache, -1, ws.X_mtp, io, s);
    gr_read(m.mlp_gr, ws.X_mtp, T, s);
    moe(m.moe, -1, ws.X_mtp, io, s);
}

void Forward::mtp_layer_prefill(const float* x_src, const StepIo& io, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const MtpWeights& m     = ctx_.weights->mtp();
    const QsaLayerState& st = ctx_.state->qsa(kMtpCache);
    if (!m.experts.w13) throw std::logic_error("MTP experts are not loaded");
    if (x_src == ws.X_mtp) throw std::invalid_argument("mtp_layer: x_src may not alias ws.X_mtp");
    const int32_t T = io.T;
    k::rmsnorm_bf16(x_src, T, dims::kStreamHidden, m.pre_fc_norm_hidden.data, ws.hid_n, s);
    dense(ws.hid_n, T * dims::kStreams, m.fc_hidden, k::linear_store_bf16(ws.h), s);
    k::embed_gather(ctx_.weights->embedding().device, io.tokens, T, nullptr, ws.emb, s);
    k::rmsnorm_bf16(ws.emb, T, dims::kHidden, m.pre_fc_norm_embedding.data, ws.emb_n, s);
    dense(ws.emb_n, T, m.fc_embedding, k::linear_store_bf16(ws.e), s);
    k::mtp_merge_streams(ws.h, ws.e, T, ws.X_mtp, s);
    gr_read(m.attn_gr, ws.X_mtp, T, s);
    const QsaWeights& w = m.attn;
    dense(ws.mix, T, w.qkv, k::linear_store_bf16(ws.qkv), s);
    dense(ws.mix, T, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_kv_append(st.kv, ws.qkv, w.q_norm.data, w.k_norm.data, io.positions, T, ws.q,
                                  ws.k, s, io.block_table, io.mrope_pos, io.mrope_ld,
                                  io.rope_delta_dev);
    k::indexer_prepare(ws.idx, io.positions, T, w.idx_q_norm.data, w.idx_k_norm.data, st.ring,
                       st.block_keys, ws.q_idx, s, io.block_table, io.mrope_pos, io.mrope_ld,
                       io.rope_delta_dev);
}

void Forward::dflash_context_materialize(int32_t T, const int32_t* pos0_dev,
                                         const int32_t* valid_count_dev, int32_t pos0_host,
                                         cudaStream_t s, int32_t active_slot) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_context_materialize: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t T_mat     = std::min(T, ws.dflash_max_ctx_rows);
    const int32_t pos_start = pos0_host + (T - T_mat);
    if (T_mat <= 0) return;

    dense(ws.dflash_feat, T_mat, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), T_mat, cfg.rms_norm_eps, ws.dflash_ctx,
                           s);
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, T_mat, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write(ws.dflash_ctx_kv, L.k_norm, pos0_dev, valid_count_dev, T_mat,
                                   pos_start, k::kDflashRingCapacity, cfg.rms_norm_eps,
                                   st.dflash_k_ring(l, active_slot),
                                   st.dflash_v_ring(l, active_slot), s);
    }
}

void Forward::dflash_draft_block(const int32_t* anchor_dev, const int32_t* pos0_dev,
                                 const int32_t* add_count_dev, const uint32_t* seq_dev,
                                 const k::SamplingConfig* sampling_cfg, int32_t* drafts_out,
                                 k::DraftDistribution* dists_out, bool use_draft_head,
                                 cudaStream_t s, int32_t active_slot,
                                 const int32_t* supp_ids_dev, const int32_t* supp_count_dev) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_block: DFlash2 is not loaded");
    }
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    constexpr int32_t B     = k::kDflashBlockSize;
    constexpr int32_t S     = k::kDflashDraftSlots;

    k::dflash_embed_block(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                          df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                          ws.dflash_n, pos0_dev, add_count_dev, ws.dflash_frontier, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, B, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.attention_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                               cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v, s);
        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                st.dflash_k_ring(l, active_slot), st.dflash_v_ring(l, active_slot),
                                ws.dflash_frontier, B, cfg.sliding_window, k::kDflashRingCapacity,
                                cfg.is_causal, ws.dflash_attn_out, ws.dflash_attn_ws, s);
        dense(ws.dflash_attn_out, B, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.attention_conv.base_kernel, ws.dflash_x,
                                          L.post_attention_layernorm, B, 0, cfg.rms_norm_eps,
                                          ws.dflash_n, s);

        dense(ws.dflash_n, B, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                               ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, B, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
        dense(ws.dflash_mlp_h, B, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                          L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                          last_layer ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
    }

    const bool use_short = (ctx_.tp_size > 1) ||
                           (use_draft_head && ctx_.weights->draft_head().codes != nullptr);
    const int32_t* supp_ids   = supp_ids_dev ? supp_ids_dev : ws.dflash_supp_ids;
    const int32_t* supp_count = supp_count_dev ? supp_count_dev : ws.dflash_supp_count;
    const bool use_supp       = use_short && (supp_ids != nullptr) && (supp_count != nullptr) &&
                                (ctx_.weights->full_lm_head().codes != nullptr);
    if (use_short && ctx_.weights->draft_head().codes == nullptr) {
        throw std::logic_error("dflash_draft_block: TP=2 requires replicated draft_head");
    }
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : dims::kVocab;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;

    const cudaStream_t aux = fork_aux(Pass::Decode, S, s);
    auto launch_supp       = [&](cudaStream_t st_s) {
        const auto& flm = ctx_.weights->full_lm_head();
        if (ctx_.dense_bf16 && flm.bf16) {
            k::dflash_score_supplement_bf16(ws.dflash_n, S, flm.bf16, supp_ids, supp_count,
                                            ws.dflash_supp_logits, st_s);
        } else {
            k::dflash_score_supplement_fp8(ws.dflash_n, S, flm.codes, flm.scales, supp_ids,
                                           supp_count, ws.dflash_supp_logits, st_s);
        }
    };
    if (aux) {
        dense(ws.dflash_n, S, df.selector().hidden_projection, k::linear_store_f32(ws.dflash_g),
              aux);
        if (use_supp) launch_supp(aux);
    }
    if (use_short) {
        draft_head(ws.dflash_n, S, ws.logits, s);
        if (!aux) {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
            if (use_supp) launch_supp(s);
        } else {
            join_aux(s);
        }
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s, use_supp ? ws.dflash_supp_logits : nullptr,
                         use_supp ? supp_ids : nullptr, use_supp ? supp_count : nullptr);
    } else {
        lm_head(ws.dflash_n, S, ws.logits, s);
        k::dflash_topk16(ws.logits, S, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                         ws.dflash_topk_ids, s);
        if (aux) {
            join_aux(s);
        } else {
            dense(ws.dflash_n, S, df.selector().hidden_projection,
                  k::linear_store_f32(ws.dflash_g), s);
        }
    }
    k::dflash_select_candidates(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                df.selector().predecessor_codebook,
                                df.selector().successor_codebook, anchor_dev, ws.dflash_frontier,
                                seq_dev, sampling_cfg, S, drafts_out, dists_out, s);
}

void Forward::batched_dflash_context_materialize(int32_t B, int32_t T_per_seq,
                                                 const int32_t* active_slots,
                                                 const int32_t* pos0_dev,
                                                 const int32_t* valid_count_dev, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("batched_dflash_context_materialize: DFlash2 is not loaded");
    }
    if (B <= 0 || T_per_seq <= 0) return;
    Workspace& ws           = *ctx_.ws;
    ModelState& st          = *ctx_.state;
    const DFlashWeights& df = *ctx_.dflash;
    const DFlashConfig& cfg = df.config();
    const int32_t M         = B * T_per_seq;

    dense(ws.dflash_feat, M, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), M, cfg.rms_norm_eps, ws.dflash_ctx, s);
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, M, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write_batched(ws.dflash_ctx_kv, L.k_norm, active_slots, pos0_dev,
                                           valid_count_dev, B, T_per_seq, k::kDflashRingCapacity,
                                           cfg.rms_norm_eps, st.dflash_k_ring_pool(l),
                                           st.dflash_v_ring_pool(l), s);
    }
}

void Forward::batched_dflash_draft(int32_t B, const int32_t* active_slots,
                                   const int32_t* anchor_dev, const int32_t* pos0_dev,
                                   const int32_t* add_count_dev, const uint32_t* seq_dev,
                                   const k::SamplingConfig* configs_dev, int32_t* drafts_out,
                                   k::DraftDistribution* dists_out, bool use_draft_head,
                                   cudaStream_t s, int32_t draft_slots,
                                   const int32_t* supp_ids_dev, const int32_t* supp_count_dev) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("batched_dflash_draft: DFlash2 is not loaded");
    }
    if (B <= 0) return;
    Workspace& ws            = *ctx_.ws;
    ModelState& st           = *ctx_.state;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    const int32_t slots      = std::clamp<int32_t>(draft_slots, 1, k::kDflashDraftSlots);
    // When DFlash2 attention is causal, tokens 0..slots never depend on slots+1..7, so truncating
    // the block to (1 + slots) cuts all 5 layers' compute and SWA q_halves proportionally with
    // exact equivalence.
    const int32_t kBlk       = cfg.is_causal ? (1 + slots) : k::kDflashBlockSize;
    const int32_t M_blk      = B * kBlk;
    const int32_t M_slots    = B * slots;

    k::dflash_embed_block_batched(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                                  df.layer(0).input_layernorm, B, kBlk, cfg.rms_norm_eps,
                                  ws.dflash_x, ws.dflash_n, pos0_dev, add_count_dev,
                                  ws.dflash_frontier, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, M_blk, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare_batched(ws.dflash_n, ws.dflash_conv_proj,
                                       L.attention_conv.base_kernel, B, kBlk, ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, M_blk, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope_batched(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                                       kBlk, cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k,
                                       ws.dflash_v, s);
        k::dflash_swa_attention_batched(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                        st.dflash_k_ring_pool(l), st.dflash_v_ring_pool(l),
                                        active_slots, ws.dflash_frontier, B, kBlk,
                                        cfg.sliding_window, k::kDflashRingCapacity, cfg.is_causal,
                                        ws.dflash_attn_out, ws.dflash_attn_ws, s);
        dense(ws.dflash_attn_out, M_blk, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        k::dflash_conv_finish_add_rmsnorm_batched(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                  L.attention_conv.base_kernel, ws.dflash_x,
                                                  L.post_attention_layernorm, B, kBlk, 0,
                                                  cfg.rms_norm_eps, ws.dflash_n, s);

        dense(ws.dflash_n, M_blk, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare_batched(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, B,
                                       kBlk, ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, M_blk, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
        dense(ws.dflash_mlp_h, M_blk, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm_batched(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                  L.mlp_conv.base_kernel, ws.dflash_x, next_norm, B,
                                                  kBlk, last_layer ? 1 : 0, cfg.rms_norm_eps,
                                                  ws.dflash_n, s,
                                                  last_layer ? (1 + slots) : -1);
    }

    const bool use_short = (ctx_.tp_size > 1) ||
                           (use_draft_head && ctx_.weights->draft_head().codes != nullptr);
    const bool use_supp  = use_short && (supp_ids_dev != nullptr) && (supp_count_dev != nullptr) &&
                           (ctx_.weights->full_lm_head().codes != nullptr);
    if (use_short && ctx_.weights->draft_head().codes == nullptr) {
        throw std::logic_error("batched_dflash_draft: replicated draft_head is required");
    }
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : dims::kVocab;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;

    // draft_head & lm_head are kFp8AutoNeverA8 (A16 only, never touch cublas/ws.linear_ws), so
    // selector.hidden_projection and 512-token supplement scoring safely overlap on aux_stream!
    const cudaStream_t aux = fork_aux(Pass::Decode, std::min<int32_t>(M_slots, 128), s);
    auto launch_supp       = [&](cudaStream_t st_s) {
        const auto& flm = ctx_.weights->full_lm_head();
        if (ctx_.dense_bf16 && flm.bf16) {
            k::dflash_score_supplement_bf16(ws.dflash_n, M_slots, flm.bf16, supp_ids_dev,
                                            supp_count_dev, ws.dflash_supp_logits, st_s);
        } else {
            k::dflash_score_supplement_fp8(ws.dflash_n, M_slots, flm.codes, flm.scales,
                                           supp_ids_dev, supp_count_dev, ws.dflash_supp_logits,
                                           st_s);
        }
    };
    if (aux) {
        dense(ws.dflash_n, M_slots, df.selector().hidden_projection,
              k::linear_store_f32(ws.dflash_g), aux);
        if (use_supp) launch_supp(aux);
    }
    if (use_short) {
        draft_head(ws.dflash_n, M_slots, ws.logits, s);
    } else {
        lm_head(ws.dflash_n, M_slots, ws.logits, s);
    }
    if (!aux) {
        dense(ws.dflash_n, M_slots, df.selector().hidden_projection,
              k::linear_store_f32(ws.dflash_g), s);
        if (use_supp) launch_supp(s);
    } else if (use_supp) {
        join_aux(s);
    }
    k::dflash_topk16(ws.logits, M_slots, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                     ws.dflash_topk_ids, s, use_supp ? ws.dflash_supp_logits : nullptr,
                     use_supp ? supp_ids_dev : nullptr, use_supp ? supp_count_dev : nullptr);
    if (aux && !use_supp) join_aux(s);
    k::dflash_select_candidates_batched(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                                        df.selector().predecessor_codebook,
                                        df.selector().successor_codebook, anchor_dev,
                                        ws.dflash_frontier, seq_dev, configs_dev, B, slots,
                                        drafts_out, dists_out, s, /*slot_base=*/0,
                                        /*per_seq_config=*/true,
                                        /*out_stride=*/k::kDflashDraftSlots);
}

void Forward::tree_ple(const TreeStepIo& tio, cudaStream_t s) {
    Workspace& ws       = *ctx_.ws;
    const PleWeights& w = ctx_.weights->ple();
    const int32_t M     = tio.M;
    if (ctx_.ple_device_table.data != nullptr) {
        k::ple_gather_dequant_tree(ctx_.ple_device_table, tio.tree, M, tio.ple_history_dev, ws.E,
                                   s);
    } else {
        const uint8_t* rows = tio.ple_rows ? tio.ple_rows : ctx_.ple_rows;
        k::ple_dequant(rows, M, ctx_.ple_weight_scale, ws.E, s);
    }
    const cudaStream_t aux = fork_aux(Pass::Verify, M, s);
    if (aux) {
        dense(ws.E, M, w.value, k::linear_store_bf16(ws.V), aux);
    }
    dense(ws.E, M, w.key, k::linear_store_bf16(ws.K), s);
    if (aux) {
        join_aux(s);
    } else {
        dense(ws.E, M, w.value, k::linear_store_bf16(ws.V), s);
    }
    const k::PleMixWeights mw{w.norm_key.data, w.norm_query.data, w.norm_conv.data, w.conv.data};
    k::ple_mix_tree(ws.X, ws.K, ws.V, mw, ctx_.state->ple_conv_state_pool(), ws.c_record, tio.tree,
                    M, ws.ple_ws, ws.ple_ws_bytes, s);
}

void Forward::tree_gdn(int32_t l, const TreeStepIo& tio, cudaStream_t s) {
    Workspace& ws          = *ctx_.ws;
    ModelState& st         = *ctx_.state;
    const GdnWeights& w    = ctx_.weights->layer(l).gdn;
    const int32_t gi       = dims::gdn_index(l);
    const int32_t M        = tio.M;
    const int32_t tp       = ctx_.tp_size;
    const int32_t conv_c   = k::gdn_dims::conv_channels(tp);
    const int32_t qkvz_ld  = k::gdn_dims::qkvz_ld(tp);
    const cudaStream_t aux = fork_aux(Pass::Verify, M, s);
    if (aux) {
        dense(ws.mix, M, w.ab, k::linear_store_f32(ws.ab), aux);
        k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, M, aux, tp);
    }
    dense(ws.mix, M, w.qkvz, k::linear_store_bf16(ws.qkvz), s);
    if (!aux) dense(ws.mix, M, w.ab, k::linear_store_f32(ws.ab), s);
    k::gdn_conv_record_tree(ws.qkvz, w.conv.data, st.gdn_pool(0), gi, tio.tree, st.gdn_records(0),
                            M, ws.conv_out, s);
    if (aux) join_aux(s);
    else k::gdn_gating(ws.ab, w.A_log.data, w.dt_bias.data, ws.g, ws.beta, M, s, tp);
    k::gdn_recurrent_record_tree(ws.conv_out, ws.g, ws.beta, st.gdn_pool(0), gi, tio.tree,
                                 st.gdn_records(0), M, ws.core, s);
    k::gdn_out_norm(ws.core, ws.qkvz + conv_c, qkvz_ld, w.norm.data, ws.normed, M, s, tp);
    if (tp == 1) {
        dense(ws.normed, M, w.out, k::linear_gr_write(ws.X, ws.inj), s);
    } else {
        const std::uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/false, M);
        const auto h             = ctx_.comm->device_handle();
        auto* tx_ptr             = h.tx_buf_as<__nv_bfloat16>(slot);
        dense(ws.normed, M, w.out, k::linear_store_bf16(tx_ptr), s);
        comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, ws.X, M);
    }
}

void Forward::tree_qsa(int32_t l, const TreeStepIo& tio, cudaStream_t s) {
    Workspace& ws           = *ctx_.ws;
    const QsaWeights& w     = ctx_.weights->layer(l).attn;
    const int32_t cache     = dims::qsa_index(l);
    const QsaLayerState& st = ctx_.state->qsa(cache);
    __nv_bfloat16* rings    = ctx_.state->indexer_rings(cache);
    const int32_t M         = tio.M;
    const int32_t tp        = ctx_.tp_size;
    const int32_t max_blk   = ctx_.state->max_blocks();
    const cudaStream_t aux  = fork_aux(Pass::Verify, M, s);
    if (aux) {
        dense(ws.mix, M, w.idx_qk, k::linear_store_bf16(ws.idx), aux);
        k::indexer_prepare_tree(ws.idx, tio.tree, M, w.idx_q_norm.data, w.idx_k_norm.data, rings,
                                ws.qsa_tree.idx_raw[cache], ws.qsa_tree.idx_blk[cache], ws.q_idx,
                                aux, tio.rope_delta_dev);
        k::indexer_score_topk_tree(ws.q_idx, st.block_keys, ws.qsa_tree.idx_blk[cache],
                                   tio.positions, tio.tree, M, max_blk, ws.score_ws,
                                   ws.score_ws_bytes, ws.selected, ws.counts, aux, tio.block_table);
    }
    dense(ws.mix, M, w.qkv, k::linear_store_bf16(ws.qkv), s);
    if (!aux) dense(ws.mix, M, w.idx_qk, k::linear_store_bf16(ws.idx), s);
    k::qsa_qk_norm_rope_tree_append(ws.qsa_tree.kv[cache], ws.qkv, w.q_norm.data, w.k_norm.data,
                                    tio.positions, M, ws.q, ws.k, s, tio.rope_delta_dev);
    if (aux) {
        join_aux(s);
    } else {
        k::indexer_prepare_tree(ws.idx, tio.tree, M, w.idx_q_norm.data, w.idx_k_norm.data, rings,
                                ws.qsa_tree.idx_raw[cache], ws.qsa_tree.idx_blk[cache], ws.q_idx, s,
                                tio.rope_delta_dev);
        k::indexer_score_topk_tree(ws.q_idx, st.block_keys, ws.qsa_tree.idx_blk[cache],
                                   tio.positions, tio.tree, M, max_blk, ws.score_ws,
                                   ws.score_ws_bytes, ws.selected, ws.counts, s, tio.block_table);
    }
    k::qsa_attention_tree(st.kv, ws.qsa_tree.kv[cache], ws.q, ws.qkv, tio.positions, tio.tree,
                          ws.selected, ws.counts, M, ws.attn_ws, ws.attn_ws_bytes, ws.attn, s,
                          tio.block_table);
    if (tp == 1) {
        dense(ws.attn, M, w.o, k::linear_gr_write(ws.X, ws.inj), s);
    } else {
        const std::uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/false, M);
        const auto h             = ctx_.comm->device_handle();
        auto* tx_ptr             = h.tx_buf_as<__nv_bfloat16>(slot);
        dense(ws.attn, M, w.o, k::linear_store_bf16(tx_ptr), s);
        comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, ws.X, M);
    }
}

void Forward::tree_step(const TreeStepIo& tio, cudaStream_t s) {
    Workspace& ws   = *ctx_.ws;
    const int32_t M = tio.M;
    if (M <= 0 || M > k::kSpecTreeMaxNodes) {
        throw std::invalid_argument("Forward::tree_step: M must be in [1, 16]");
    }
    k::embed_gather(ctx_.weights->embedding().device, tio.tokens, M, ws.X, nullptr, s);

    StepIo moe_io;
    moe_io.T    = M;
    moe_io.pass = Pass::Verify;

    for (int32_t l = 0; l < dims::kLayers; ++l) {
        const LayerWeights& L = ctx_.weights->layer(l);
        if (l == dims::kPleLayer) tree_ple(tio, s);
        gr_read(L.attn_gr, ws.X, M, s, /*skip_norm=*/false);
        if (tio.capture_dflash && ctx_.dflash && ctx_.dflash->loaded()) {
            const int32_t tap_slot = ctx_.dflash->tap_slot_for_layer(l);
            if (tap_slot >= 0) {
                k::dflash_capture_tap(ws.mix, M, 0, tap_slot, ws.dflash_feat, s);
            }
        }
        if (L.qsa) {
            tree_qsa(l, tio, s);
        } else {
            tree_gdn(l, tio, s);
        }
        gr_read(L.mlp_gr, ws.X, M, s, /*skip_norm=*/false);
        moe(L.moe, l, ws.X, moe_io, s, nullptr);
    }
    final_mixer(ctx_.weights->mixer(), ws.X, M, ws.mix, s);
    lm_head(ws.mix, M, ws.logits, s);
}

void Forward::qsa_tree_commit_all(const k::SpecTreeCommit* commit_dev,
                                  const int32_t* block_table_dev, cudaStream_t s) {
    Workspace& ws  = *ctx_.ws;
    ModelState& st = *ctx_.state;
    k::QsaTreeCommitTable tbl{};
    tbl.num_layers = k::kQsaTreeLayers;
    for (int32_t c = 0; c < k::kQsaTreeLayers; ++c) {
        const QsaLayerState& qs = st.qsa(c);
        const k::QsaKvCache& tk = ws.qsa_tree.kv[c];
        tbl.dst_k[c]            = qs.kv.k;
        tbl.dst_v[c]            = qs.kv.v;
        tbl.dst_ks[c]           = qs.kv.k_scale;
        tbl.dst_vs[c]           = qs.kv.v_scale;
        tbl.src_k[c]            = tk.k;
        tbl.src_v[c]            = tk.v;
        tbl.src_ks[c]           = tk.k_scale;
        tbl.src_vs[c]           = tk.v_scale;
        tbl.dst_ring_pool[c]    = st.indexer_rings(c);
        tbl.dst_block_keys[c]   = qs.block_keys;
        tbl.src_idx_raw[c]      = ws.qsa_tree.idx_raw[c];
        tbl.src_idx_blk[c]      = ws.qsa_tree.idx_blk[c];
    }
    k::qsa_tree_commit(tbl, st.kv_format(), dims::kQsaKvHeads / ctx_.tp_size, commit_dev,
                       block_table_dev, s);
}

void Forward::dflash_tree_context_materialize(const int32_t* active_slot_dev,
                                              const int32_t* pos0_dev,
                                              const k::SpecTreeCommit* commit_dev, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_tree_context_materialize: DFlash2 is not loaded");
    }
    Workspace& ws            = *ctx_.ws;
    ModelState& st           = *ctx_.state;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    constexpr int32_t kMaxL  = k::kSpecTreeMaxDepth;  // 8

    step_gather_dflash_taps(ws.dflash_feat, commit_dev, ws.dflash_feat_tree, s);
    dense(ws.dflash_feat_tree, kMaxL, df.fc(), k::linear_store_bf16(ws.dflash_ctx), s);
    k::dflash_rmsnorm_bf16(ws.dflash_ctx, df.hidden_norm(), kMaxL, cfg.rms_norm_eps, ws.dflash_ctx,
                           s);
    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_ctx, kMaxL, L.kv_proj, k::linear_store_bf16(ws.dflash_ctx_kv), s);
        k::dflash_context_kv_write_batched(ws.dflash_ctx_kv, L.k_norm, active_slot_dev, pos0_dev,
                                           &commit_dev->count, 1, kMaxL, k::kDflashRingCapacity,
                                           cfg.rms_norm_eps, st.dflash_k_ring_pool(l),
                                           st.dflash_v_ring_pool(l), s);
    }
}

void Forward::dflash_draft_tree(const int32_t* active_slot_dev, const int32_t* anchor_dev,
                                const int32_t* pos0_dev, const int32_t* add_count_dev,
                                const uint32_t* seq_dev, const k::SamplingConfig* cfg_dev,
                                int32_t max_nodes, float greedy_tree_temp,
                                float sampled_temp_scale_override, float sampled_cut_override,
                                k::SpecTreeDesc* tree_out, k::DraftDistribution* node_dists_out,
                                int32_t* spine_drafts_out, bool use_draft_head, cudaStream_t s) {
    if (!ctx_.dflash || !ctx_.dflash->loaded()) {
        throw std::logic_error("dflash_draft_tree: DFlash2 is not loaded");
    }
    Workspace& ws            = *ctx_.ws;
    ModelState& st           = *ctx_.state;
    const DFlashWeights& df  = *ctx_.dflash;
    const DFlashConfig& cfg  = df.config();
    constexpr int32_t kBlk   = k::kDflashBlockSize;   // 8
    constexpr int32_t kSlots = k::kDflashDraftSlots;  // 7

    k::dflash_embed_block_batched(ctx_.weights->embedding().device, anchor_dev, cfg.mask_token_id,
                                  df.layer(0).input_layernorm, 1, kBlk, cfg.rms_norm_eps,
                                  ws.dflash_x, ws.dflash_n, pos0_dev, add_count_dev,
                                  ws.dflash_frontier, s);

    for (int32_t l = 0; l < k::kDflashLayers; ++l) {
        const auto& L = df.layer(l);
        dense(ws.dflash_n, kBlk, L.attention_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare_batched(ws.dflash_n, ws.dflash_conv_proj,
                                       L.attention_conv.base_kernel, 1, kBlk, ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, kBlk, L.qkv_proj, k::linear_store_bf16(ws.dflash_qkv), s);
        k::dflash_qk_norm_rope_batched(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, 1,
                                       kBlk, cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k,
                                       ws.dflash_v, s);
        k::dflash_swa_attention_batched(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                        st.dflash_k_ring_pool(l), st.dflash_v_ring_pool(l),
                                        active_slot_dev, ws.dflash_frontier, 1, kBlk,
                                        cfg.sliding_window, k::kDflashRingCapacity, cfg.is_causal,
                                        ws.dflash_attn_out, ws.dflash_attn_ws, s);
        dense(ws.dflash_attn_out, kBlk, L.o_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        k::dflash_conv_finish_add_rmsnorm_batched(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                  L.attention_conv.base_kernel, ws.dflash_x,
                                                  L.post_attention_layernorm, 1, kBlk, 0,
                                                  cfg.rms_norm_eps, ws.dflash_n, s);

        dense(ws.dflash_n, kBlk, L.mlp_conv.kernel_projection,
              k::linear_store_bf16(ws.dflash_conv_proj), s);
        k::dflash_conv_prepare_batched(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel, 1,
                                       kBlk, ws.dflash_conv_in, s);
        dense(ws.dflash_conv_in, kBlk, L.gate_up_proj, k::linear_swiglu(ws.dflash_mlp_h), s);
        dense(ws.dflash_mlp_h, kBlk, L.down_proj, k::linear_store_bf16(ws.dflash_sub_out), s);
        const bool last_layer          = (l + 1 == k::kDflashLayers);
        const __nv_bfloat16* next_norm = last_layer ? df.norm() : df.layer(l + 1).input_layernorm;
        k::dflash_conv_finish_add_rmsnorm_batched(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                  L.mlp_conv.base_kernel, ws.dflash_x, next_norm, 1,
                                                  kBlk, last_layer ? 1 : 0, cfg.rms_norm_eps,
                                                  ws.dflash_n, s, last_layer ? kBlk : -1);
    }

    const bool use_short = (ctx_.tp_size > 1) ||
                           (use_draft_head && ctx_.weights->draft_head().codes != nullptr);
    if (use_short && ctx_.weights->draft_head().codes == nullptr) {
        throw std::logic_error("dflash_draft_tree: replicated draft_head is required");
    }
    const int32_t vocab  = use_short ? ctx_.weights->draft_head().n : dims::kVocab;
    const int32_t* idmap = use_short ? ctx_.weights->draft_vocab() : nullptr;

    const cudaStream_t aux = fork_aux(Pass::Decode, kSlots, s);
    if (aux) {
        dense(ws.dflash_n, kSlots, df.selector().hidden_projection,
              k::linear_store_f32(ws.dflash_g), aux);
    }
    if (use_short) {
        draft_head(ws.dflash_n, kSlots, ws.logits, s);
    } else {
        lm_head(ws.dflash_n, kSlots, ws.logits, s);
    }
    if (!aux) {
        dense(ws.dflash_n, kSlots, df.selector().hidden_projection,
              k::linear_store_f32(ws.dflash_g), s);
    }
    k::dflash_topk16(ws.logits, kSlots, vocab, idmap, ws.dflash_topk_ws, ws.dflash_topk_vals,
                     ws.dflash_topk_ids, s);
    if (aux) join_aux(s);

    k::dflash_select_tree(ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                          df.selector().predecessor_codebook, df.selector().successor_codebook,
                          anchor_dev, ws.dflash_frontier, seq_dev, cfg_dev, 1, kSlots, max_nodes,
                          greedy_tree_temp, sampled_temp_scale_override, sampled_cut_override,
                          tree_out, node_dists_out, spine_drafts_out, s, /*per_seq_config=*/false);
}

}  // namespace qwengine::model
