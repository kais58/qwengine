#include "model/weights.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/linear/linear.h"
#include "model/step_kernels.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwengine::model {
namespace {

using namespace qwengine::dims;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up_u64(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Per-layer NVFP4 expert byte sizes (256 experts, H=2048, I = 512/tp_size).
struct ExpertLayerLayout {
    std::int32_t inter_dim = kExpertInter;
    std::uint64_t w13_codes  = 0;
    std::uint64_t w13_scales = 0;
    std::uint64_t w2_codes   = 0;
    std::uint64_t w2_scales  = 0;
    std::uint64_t factors    = 0;

    std::uint64_t off_w13_codes  = 0;
    std::uint64_t off_w13_scales = 0;
    std::uint64_t off_w13_gate_f = 0;
    std::uint64_t off_w13_up_f   = 0;
    std::uint64_t off_w2_codes   = 0;
    std::uint64_t off_w2_scales  = 0;
    std::uint64_t off_w2_f       = 0;
    std::uint64_t total          = 0;

    static ExpertLayerLayout for_tp(int tp_size) {
        ExpertLayerLayout L;
        L.inter_dim  = kExpertInter / tp_size;
        L.w13_codes  = std::uint64_t(kExperts) * (2 * L.inter_dim) * (kHidden / 2);
        L.w13_scales = std::uint64_t(kExperts) * (2 * L.inter_dim) * (kHidden / 16);
        L.w2_codes   = std::uint64_t(kExperts) * kHidden * (L.inter_dim / 2);
        L.w2_scales  = std::uint64_t(kExperts) * kHidden * (L.inter_dim / 16);
        L.factors    = align_up_u64(std::uint64_t(kExperts) * sizeof(float));

        L.off_w13_codes  = 0;
        L.off_w13_scales = align_up_u64(L.off_w13_codes + L.w13_codes);
        L.off_w13_gate_f = align_up_u64(L.off_w13_scales + L.w13_scales);
        L.off_w13_up_f   = align_up_u64(L.off_w13_gate_f + L.factors);
        L.off_w2_codes   = align_up_u64(L.off_w13_up_f + L.factors);
        L.off_w2_scales  = align_up_u64(L.off_w2_codes + L.w2_codes);
        L.off_w2_f       = align_up_u64(L.off_w2_scales + L.w2_scales);
        L.total          = align_up_u64(L.off_w2_f + L.factors);
        return L;
    }
};

kernels::Nvfp4Experts bind_experts(std::uint8_t* base, const ExpertLayerLayout& L) {
    kernels::Nvfp4Experts e{};
    e.w13             = base + L.off_w13_codes;
    e.w13_scale       = base + L.off_w13_scales;
    e.w13_gate_factor = reinterpret_cast<const float*>(base + L.off_w13_gate_f);
    e.w13_up_factor   = reinterpret_cast<const float*>(base + L.off_w13_up_f);
    e.w2              = base + L.off_w2_codes;
    e.w2_scale        = base + L.off_w2_scales;
    e.w2_factor       = reinterpret_cast<const float*>(base + L.off_w2_f);
    e.inter_dim       = L.inter_dim;
    return e;
}

// Tracks two linear arenas during layout (pass 1: size, pass 2: bind & upload).
struct DenseBuilder {
    std::uint64_t dense_cur = 0;
    std::uint64_t bf16_cur  = 0;
    bool dense_bf16         = false;

    std::uint64_t alloc_dense(std::uint64_t bytes) {
        const std::uint64_t off = align_up_u64(dense_cur);
        dense_cur               = off + bytes;
        return off;
    }
    std::uint64_t alloc_bf16(std::uint64_t bytes) {
        const std::uint64_t off = align_up_u64(bf16_cur);
        bf16_cur                = off + bytes;
        return off;
    }
};

enum class DenseKind { Fp8Row, Bf16, F32, F32OnePlus };

struct TensorSlice {
    std::string name;
    // Row/flat slice (when col_stride == 0): reads [elem_offset .. elem_offset + elem_count).
    // elem_count < 0 means read the entire tensor.
    std::int64_t elem_offset = 0;
    std::int64_t elem_count  = -1;
    // Column slice (when col_stride > 0): source is [rows, col_stride]; copies cols
    // [col_offset .. col_offset + take_cols) for each row.
    std::int32_t col_stride  = 0;
    std::int32_t col_offset  = 0;
    std::int32_t take_cols   = 0;
};

struct DensePlanItem {
    DenseKind kind;
    std::int32_t n     = 0;
    std::int32_t src_n = 0;
    std::int32_t k     = 0;  // 1 for 1D F32
    std::vector<TensorSlice> srcs;
    bool grup_permute = false;
    std::uint64_t data_off   = 0;
    std::uint64_t scale_off  = 0;
    std::uint64_t bf16_off   = 0;
    void* target_ptr         = nullptr;  // Fp8Weight*, Bf16Weight*, or F32Weight*
};

TensorSlice full_slice(std::string name) { return TensorSlice{std::move(name)}; }

TensorSlice row_slice(std::string name, std::int64_t elem_offset, std::int64_t elem_count) {
    TensorSlice s;
    s.name        = std::move(name);
    s.elem_offset = elem_offset;
    s.elem_count  = elem_count;
    return s;
}

TensorSlice col_slice(std::string name, std::int32_t col_stride, std::int32_t col_offset,
                      std::int32_t take_cols) {
    TensorSlice s;
    s.name       = std::move(name);
    s.col_stride = col_stride;
    s.col_offset = col_offset;
    s.take_cols  = take_cols;
    return s;
}

void read_bf16_slices(const SafetensorsModel& model, const std::vector<TensorSlice>& srcs,
                      std::int64_t expect_elems, std::uint16_t* dst, std::uint64_t& bytes_read) {
    std::int64_t done = 0;
    std::vector<std::uint16_t> full_buf;
    for (const auto& sl : srcs) {
        const auto ref = model.at(sl.name);
        if (ref->dtype != "BF16") {
            throw std::runtime_error("weights: expected BF16 for " + sl.name + ", got " +
                                     ref->dtype);
        }
        const std::int64_t total_elems = ref->numel();
        if (sl.col_stride > 0) {
            if (total_elems % sl.col_stride != 0 ||
                sl.col_offset + sl.take_cols > sl.col_stride) {
                throw std::runtime_error("weights: invalid col_slice for " + sl.name);
            }
            const std::int64_t rows  = total_elems / sl.col_stride;
            const std::int64_t elems = rows * sl.take_cols;
            if (done + elems > expect_elems) {
                throw std::runtime_error("weights: size overflow reading col_slice " + sl.name);
            }
            full_buf.resize(std::size_t(total_elems));
            ref.file->read(*ref.tensor, full_buf.data());
            bytes_read += ref->bytes;
            for (std::int64_t r = 0; r < rows; ++r) {
                std::memcpy(dst + done + r * sl.take_cols,
                            full_buf.data() + r * sl.col_stride + sl.col_offset,
                            std::size_t(sl.take_cols) * sizeof(std::uint16_t));
            }
            done += elems;
        } else if (sl.elem_count < 0) {
            if (done + total_elems > expect_elems) {
                throw std::runtime_error("weights: size overflow reading " + sl.name);
            }
            ref.file->read(*ref.tensor, dst + done);
            bytes_read += ref->bytes;
            done += total_elems;
        } else {
            if (sl.elem_offset < 0 || sl.elem_offset + sl.elem_count > total_elems) {
                throw std::runtime_error("weights: invalid row_slice for " + sl.name);
            }
            if (done + sl.elem_count > expect_elems) {
                throw std::runtime_error("weights: size overflow reading row_slice " + sl.name);
            }
            const std::size_t byte_off = std::size_t(sl.elem_offset) * sizeof(std::uint16_t);
            const std::size_t nb       = std::size_t(sl.elem_count) * sizeof(std::uint16_t);
            ref.file->read_range(ref->offset + byte_off, nb, dst + done);
            bytes_read += nb;
            done += sl.elem_count;
        }
    }
    if (done != expect_elems) {
        throw std::runtime_error("weights: element count mismatch for " + srcs.front().name +
                                 " (got " + std::to_string(done) + ", expected " +
                                 std::to_string(expect_elems) + ")");
    }
}

void read_single_u8(const SafetensorsModel& model, const std::string& name,
                    std::uint64_t expect_bytes, std::uint8_t* dst, std::uint64_t& bytes_read) {
    const auto ref = model.at(name);
    if (ref->bytes != expect_bytes) {
        throw std::runtime_error("weights: " + name + " has " + std::to_string(ref->bytes) +
                                 " B, expected " + std::to_string(expect_bytes));
    }
    ref.file->read(*ref.tensor, dst);
    bytes_read += ref->bytes;
}

void read_range_u8(const SafetensorsModel& model, const std::string& name,
                   std::uint64_t expect_total_bytes, std::uint64_t byte_off,
                   std::uint64_t read_bytes, std::uint8_t* dst, std::uint64_t& bytes_read) {
    const auto ref = model.at(name);
    if (ref->bytes != expect_total_bytes || byte_off + read_bytes > expect_total_bytes) {
        throw std::runtime_error("weights: " + name + " range mismatch");
    }
    ref.file->read_range(ref->offset + byte_off, read_bytes, dst);
    bytes_read += read_bytes;
}

float read_scalar_f32(const SafetensorsModel& model, const std::string& name,
                      std::uint64_t& bytes_read) {
    const auto ref = model.at(name);
    if (ref->dtype != "F32" || ref->bytes != sizeof(float)) {
        throw std::runtime_error("weights: expected scalar F32 for " + name);
    }
    float v = 0.0f;
    ref.file->read(*ref.tensor, &v);
    bytes_read += sizeof(float);
    return v;
}

}  // namespace

ModelWeights ModelWeights::load(const SafetensorsModel& model, cudaStream_t stream,
                                const WeightsOptions& options) {
    if (options.tp_size != 1 && options.tp_size != 2) {
        throw std::invalid_argument("weights: tp_size must be 1 or 2");
    }
    if (options.tp_rank < 0 || options.tp_rank >= options.tp_size) {
        throw std::invalid_argument("weights: tp_rank out of range");
    }
    const int tp     = options.tp_size;
    const int r      = options.tp_rank;
    const auto exp_L = ExpertLayerLayout::for_tp(tp);

    const auto t0 = std::chrono::steady_clock::now();
    ModelWeights w;
    w.tp_size_ = tp;
    w.tp_rank_ = r;
    std::vector<DensePlanItem> plan;
    DenseBuilder b;
    b.dense_bf16 = options.dense_bf16;

    auto add_fp8 = [&](Fp8Weight* dst, std::int32_t n, std::int32_t k,
                       std::vector<TensorSlice> srcs, bool grup = false) {
        DensePlanItem it;
        it.kind         = DenseKind::Fp8Row;
        it.n            = n;
        it.k            = k;
        it.srcs         = std::move(srcs);
        it.grup_permute = grup;
        it.data_off     = b.alloc_dense(std::uint64_t(n) * std::uint64_t(k));
        it.scale_off    = b.alloc_dense(std::uint64_t(n) * sizeof(__nv_bfloat16));
        if (options.dense_bf16) {
            it.bf16_off = b.alloc_bf16(std::uint64_t(n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        }
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };
    auto add_bf16 = [&](Bf16Weight* dst, std::int32_t n, std::int32_t k,
                        std::vector<TensorSlice> srcs, std::int32_t padded_n = 0) {
        const std::int32_t out_n = padded_n > 0 ? padded_n : n;
        DensePlanItem it;
        it.kind       = DenseKind::Bf16;
        it.n          = out_n;
        it.src_n      = n;
        it.k          = k;
        it.srcs       = std::move(srcs);
        it.data_off   = b.alloc_dense(std::uint64_t(out_n) * std::uint64_t(k) * sizeof(__nv_bfloat16));
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };
    auto add_f32_slices = [&](F32Weight* dst, std::int32_t count, std::vector<TensorSlice> srcs,
                              bool onepw) {
        DensePlanItem it;
        it.kind       = onepw ? DenseKind::F32OnePlus : DenseKind::F32;
        it.n          = count;
        it.k          = 1;
        it.srcs       = std::move(srcs);
        it.data_off   = b.alloc_dense(std::uint64_t(count) * sizeof(float));
        it.target_ptr = dst;
        plan.push_back(std::move(it));
    };
    auto add_f32 = [&](F32Weight* dst, std::int32_t count, std::string src, bool onepw) {
        add_f32_slices(dst, count, {full_slice(std::move(src))}, onepw);
    };

    const std::string hfp = "model.language_model.";
    auto add_gr = [&](GrWeights& g, const std::string& pfx) {
        add_f32(&g.hc_norm, kStreamHidden, pfx + ".hc_norm.weight", true);
        add_fp8(&g.down, kGrLowRank, kStreamHidden, {full_slice(pfx + ".input_mix_weight_down.weight")});
        add_fp8(&g.up, kStreamHidden, kGrLowRankPadded,
                {full_slice(pfx + ".input_mix_weight_up.weight")}, true);
        add_bf16(&g.inject, kStreams, kStreamHidden, {full_slice(pfx + ".block_inject_weight.weight")});
    };
    auto add_mixer = [&](MixerWeights& m, const std::string& pfx) {
        add_f32(&m.hc_norm, kStreamHidden, pfx + ".hc_norm.weight", true);
        add_fp8(&m.down, kGrLowRank, kStreamHidden, {full_slice(pfx + ".input_mix_weight_down.weight")});
        add_fp8(&m.up, kStreamHidden, kGrLowRankPadded,
                {full_slice(pfx + ".input_mix_weight_up.weight")}, true);
    };
    auto add_qsa = [&](QsaWeights& q, const std::string& pfx) {
        if (tp == 1) {
            add_fp8(&q.qkv, kQsaQkvRows, kHidden,
                    {full_slice(pfx + ".q_proj.weight"), full_slice(pfx + ".k_proj.weight"),
                     full_slice(pfx + ".v_proj.weight")});
            add_fp8(&q.o, kHidden, kQsaAttnOut, {full_slice(pfx + ".o_proj.weight")});
        } else {
            const std::int32_t q_rows  = kQsaQProjRows / tp;                // 4096
            const std::int32_t kv_rows = (kQsaKvHeads / tp) * kQsaHeadDim;  // 256
            add_fp8(&q.qkv, q_rows + 2 * kv_rows, kHidden,
                    {row_slice(pfx + ".q_proj.weight", std::int64_t(r) * q_rows * kHidden,
                               std::int64_t(q_rows) * kHidden),
                     row_slice(pfx + ".k_proj.weight", std::int64_t(r) * kv_rows * kHidden,
                               std::int64_t(kv_rows) * kHidden),
                     row_slice(pfx + ".v_proj.weight", std::int64_t(r) * kv_rows * kHidden,
                               std::int64_t(kv_rows) * kHidden)});
            const std::int32_t o_k = kQsaAttnOut / tp;  // 2048
            add_fp8(&q.o, kHidden, o_k,
                    {col_slice(pfx + ".o_proj.weight", kQsaAttnOut, r * o_k, o_k)});
        }
        add_f32(&q.q_norm, kQsaHeadDim, pfx + ".q_norm.weight", true);
        add_f32(&q.k_norm, kQsaHeadDim, pfx + ".k_norm.weight", true);
        add_bf16(&q.idx_qk, kIndexerRows, kHidden, {full_slice(pfx + ".indexer.index_qk_proj.weight")});
        add_f32(&q.idx_q_norm, kIndexerHeadDim, pfx + ".indexer.q_layernorm.weight", true);
        add_f32(&q.idx_k_norm, kIndexerHeadDim, pfx + ".indexer.k_layernorm.weight", true);
    };
    auto add_moe = [&](MoeWeights& m, const std::string& pfx) {
        add_bf16(&m.router, kRouterRows, kHidden,
                 {full_slice(pfx + ".gate.weight"), full_slice(pfx + ".shared_expert_gate.weight")},
                 kRouterStride);
        if (tp == 1) {
            add_fp8(&m.shared_gate_up, 2 * kSharedInter, kHidden,
                    {full_slice(pfx + ".shared_expert.gate_proj.weight"),
                     full_slice(pfx + ".shared_expert.up_proj.weight")});
            add_fp8(&m.shared_down, kHidden, kSharedInter,
                    {full_slice(pfx + ".shared_expert.down_proj.weight")});
        } else {
            const std::int32_t sh = kSharedInter / tp;  // 256
            add_fp8(&m.shared_gate_up, 2 * sh, kHidden,
                    {row_slice(pfx + ".shared_expert.gate_proj.weight",
                               std::int64_t(r) * sh * kHidden, std::int64_t(sh) * kHidden),
                     row_slice(pfx + ".shared_expert.up_proj.weight",
                               std::int64_t(r) * sh * kHidden, std::int64_t(sh) * kHidden)});
            add_fp8(&m.shared_down, kHidden, sh,
                    {col_slice(pfx + ".shared_expert.down_proj.weight", kSharedInter, r * sh, sh)});
        }
    };

    // Main model dense weights: always load the full FP8 lm_head [kVocab, kHidden] so TP=2 ranks
    // can score per-sequence / batched 512-token DFlash2 prompt supplements and build draft_head
    // directly on GPU without RDMA or extra safetensors reads. `lm_head_` is bound below as a
    // zero-copy rank slice of `full_lm_head_` (124160 * 2048 B and 124160 * 2 B are 256B-aligned).
    add_fp8(&w.full_lm_head_, kVocab, kHidden, {full_slice("lm_head.weight")});
    add_mixer(w.mixer_, hfp + "hyper_connection_mixer");
    for (int i = 0; i < kLayers; ++i) {
        LayerWeights& L       = w.layers_[std::size_t(i)];
        L.qsa                 = is_qsa_layer(i);
        const std::string pfx = hfp + "layers." + std::to_string(i);
        add_gr(L.attn_gr, pfx + ".attn_hyper_connection");
        add_gr(L.mlp_gr, pfx + ".mlp_hyper_connection");
        if (L.qsa) {
            add_qsa(L.attn, pfx + ".self_attn");
        } else {
            const std::string a = pfx + ".linear_attn";
            if (tp == 1) {
                add_fp8(&L.gdn.qkvz, kGdnQkvzRows, kHidden,
                        {full_slice(a + ".in_proj_qkv.weight"),
                         full_slice(a + ".in_proj_z.weight")});
                add_bf16(&L.gdn.ab, 2 * kGdnValueHeads, kHidden,
                         {full_slice(a + ".in_proj_a.weight"),
                          full_slice(a + ".in_proj_b.weight")});
                add_f32(&L.gdn.conv, kGdnConvChannels * kGdnConvWidth, a + ".conv1d.weight", false);
                add_f32(&L.gdn.A_log, kGdnValueHeads, a + ".A_log", false);
                add_f32(&L.gdn.dt_bias, kGdnValueHeads, a + ".dt_bias", false);
                add_fp8(&L.gdn.out, kHidden, kGdnValueDim, {full_slice(a + ".out_proj.weight")});
            } else {
                const std::int32_t k_dim = kGdnKeyDim / tp;     // 1024
                const std::int32_t v_dim = kGdnValueDim / tp;   // 2048
                const std::int32_t vh    = kGdnValueHeads / tp; // 16
                add_fp8(&L.gdn.qkvz, 2 * k_dim + 2 * v_dim, kHidden,
                        {row_slice(a + ".in_proj_qkv.weight", std::int64_t(r) * k_dim * kHidden,
                                   std::int64_t(k_dim) * kHidden),
                         row_slice(a + ".in_proj_qkv.weight",
                                   std::int64_t(kGdnKeyDim + r * k_dim) * kHidden,
                                   std::int64_t(k_dim) * kHidden),
                         row_slice(a + ".in_proj_qkv.weight",
                                   std::int64_t(2 * kGdnKeyDim + r * v_dim) * kHidden,
                                   std::int64_t(v_dim) * kHidden),
                         row_slice(a + ".in_proj_z.weight", std::int64_t(r) * v_dim * kHidden,
                                   std::int64_t(v_dim) * kHidden)});
                add_bf16(&L.gdn.ab, 2 * vh, kHidden,
                         {row_slice(a + ".in_proj_a.weight", std::int64_t(r) * vh * kHidden,
                                    std::int64_t(vh) * kHidden),
                          row_slice(a + ".in_proj_b.weight", std::int64_t(r) * vh * kHidden,
                                    std::int64_t(vh) * kHidden)});
                add_f32_slices(
                    &L.gdn.conv, (2 * k_dim + v_dim) * kGdnConvWidth,
                    {row_slice(a + ".conv1d.weight", std::int64_t(r) * k_dim * kGdnConvWidth,
                               std::int64_t(k_dim) * kGdnConvWidth),
                     row_slice(a + ".conv1d.weight",
                               std::int64_t(kGdnKeyDim + r * k_dim) * kGdnConvWidth,
                               std::int64_t(k_dim) * kGdnConvWidth),
                     row_slice(a + ".conv1d.weight",
                               std::int64_t(2 * kGdnKeyDim + r * v_dim) * kGdnConvWidth,
                               std::int64_t(v_dim) * kGdnConvWidth)},
                    false);
                add_f32_slices(&L.gdn.A_log, vh, {row_slice(a + ".A_log", r * vh, vh)}, false);
                add_f32_slices(&L.gdn.dt_bias, vh, {row_slice(a + ".dt_bias", r * vh, vh)}, false);
                add_fp8(&L.gdn.out, kHidden, v_dim,
                        {col_slice(a + ".out_proj.weight", kGdnValueDim, r * v_dim, v_dim)});
            }
            add_f32(&L.gdn.norm, kGdnHeadDim, a + ".norm.weight", false);
        }
        add_moe(L.moe, pfx + ".mlp");
        if (i == kPleLayer) {
            const std::string p = pfx + ".ple";
            add_fp8(&w.ple_.key, kStreamHidden, kHidden, {full_slice(p + ".key_proj.weight")});
            add_fp8(&w.ple_.value, kHidden, kHidden, {full_slice(p + ".value_proj.weight")});
            add_f32(&w.ple_.norm_key, kStreamHidden, p + ".norm_key.weight", true);
            add_f32(&w.ple_.norm_query, kStreamHidden, p + ".norm_query.weight", true);
            add_f32(&w.ple_.norm_conv, kStreamHidden, p + ".norm_conv.weight", true);
            add_f32(&w.ple_.conv, kStreamHidden * kPleConvTaps, p + ".conv1d.weight", false);
        }
    }

    // MTP dense weights (TP=1 only; TP=2 uses DFlash2 speculative decoding).
    const bool has_mtp =
        (tp == 1) && options.load_mtp_experts && model.contains("mtp.fc_embedding.weight");
    if (has_mtp) {
        add_fp8(&w.mtp_.fc_embedding, kHidden, kHidden, {full_slice("mtp.fc_embedding.weight")});
        add_fp8(&w.mtp_.fc_hidden, kHidden, kHidden, {full_slice("mtp.fc_hidden.weight")});
        add_f32(&w.mtp_.pre_fc_norm_embedding, kHidden, "mtp.pre_fc_norm_embedding.weight", true);
        add_f32(&w.mtp_.pre_fc_norm_hidden, kStreamHidden, "mtp.pre_fc_norm_hidden.weight", true);
        add_gr(w.mtp_.attn_gr, "mtp.layers.0.attn_hyper_connection");
        add_gr(w.mtp_.mlp_gr, "mtp.layers.0.mlp_hyper_connection");
        add_qsa(w.mtp_.attn, "mtp.layers.0.self_attn");
        add_moe(w.mtp_.moe, "mtp.layers.0.mlp");
        add_mixer(w.mtp_.mixer, "mtp.hyper_connection_mixer");
    }

    // Allocate device buffers for dense weights and routed experts.
    w.dense_ = DeviceBuffer(align_up_u64(b.dense_cur));
    if (options.dense_bf16 && b.bf16_cur > 0) {
        w.bf16_ = DeviceBuffer(align_up_u64(b.bf16_cur));
    }
    const std::uint64_t total_expert_layers = std::uint64_t(kLayers) + (has_mtp ? 1u : 0u);
    w.experts_ = DeviceBuffer(total_expert_layers * exp_L.total);

    auto* d_base   = static_cast<std::uint8_t*>(w.dense_.p);
    auto* d16_base = static_cast<std::uint8_t*>(w.bf16_.p);

    // 1. Upload + quantize dense weights (chunked staging <= 160 MiB peak temp VRAM).
    constexpr std::int32_t kMaxChunkRows = 32768;
    constexpr std::size_t kStageElems    = std::size_t(kMaxChunkRows) * std::size_t(kHidden);  // 128 MiB BF16
    DeviceBuffer d_stage(kStageElems * sizeof(__nv_bfloat16));
    PinnedHostBuffer h_stage(kStageElems * sizeof(__nv_bfloat16));
    std::vector<std::uint16_t> tmp_host;
    std::vector<float> tmp_f32;

    std::uint64_t bytes_read = 0;
    std::uint64_t h2d_bytes  = 0;

    for (const auto& it : plan) {
        if (it.kind == DenseKind::Fp8Row) {
            auto* dst   = static_cast<Fp8Weight*>(it.target_ptr);
            dst->codes  = d_base + it.data_off;
            dst->scales = reinterpret_cast<const __nv_bfloat16*>(d_base + it.scale_off);
            dst->bf16   = options.dense_bf16
                              ? reinterpret_cast<const __nv_bfloat16*>(d16_base + it.bf16_off)
                              : nullptr;
            dst->n = it.n;
            dst->k = it.k;

            const std::int64_t total_elems = std::int64_t(it.n) * it.k;
            tmp_host.resize(std::size_t(total_elems));
            read_bf16_slices(model, it.srcs, total_elems, tmp_host.data(), bytes_read);

            if (it.grup_permute) {
                // [4, H, 256] -> permute(1, 0, 2) -> [H, 4, 256] = [8192, 256]
                std::vector<std::uint16_t> perm(tmp_host.size());
                for (int s = 0; s < kStreams; ++s) {
                    for (int d = 0; d < kHidden; ++d) {
                        const std::size_t src_row = std::size_t(s) * kHidden + std::size_t(d);
                        const std::size_t dst_row = std::size_t(d) * kStreams + std::size_t(s);
                        std::memcpy(perm.data() + dst_row * kGrLowRank,
                                    tmp_host.data() + src_row * kGrLowRank,
                                    std::size_t(kGrLowRank) * sizeof(std::uint16_t));
                    }
                }
                tmp_host.swap(perm);
            }

            const std::int32_t chunk_rows =
                std::max<std::int32_t>(1, static_cast<std::int32_t>(kStageElems / std::size_t(it.k)));
            for (std::int32_t r0 = 0; r0 < it.n; r0 += chunk_rows) {
                const std::int32_t rows = std::min(chunk_rows, it.n - r0);
                const std::size_t nb    = std::size_t(rows) * std::size_t(it.k) * sizeof(std::uint16_t);
                std::memcpy(h_stage.data(), tmp_host.data() + std::size_t(r0) * std::size_t(it.k), nb);
                CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb, cudaMemcpyHostToDevice, stream));
                h2d_bytes += nb;
                if (options.dense_bf16) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        d16_base + it.bf16_off + std::size_t(r0) * std::size_t(it.k) * 2, d_stage.p,
                        nb, cudaMemcpyDeviceToDevice, stream));
                }
                kernels::quantize_bf16_to_fp8_row(
                    static_cast<const __nv_bfloat16*>(d_stage.p), rows, it.k,
                    d_base + it.data_off + std::size_t(r0) * std::size_t(it.k),
                    reinterpret_cast<__nv_bfloat16*>(d_base + it.scale_off) + r0, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else if (it.kind == DenseKind::Bf16) {
            auto* dst = static_cast<Bf16Weight*>(it.target_ptr);
            dst->data = reinterpret_cast<const __nv_bfloat16*>(d_base + it.data_off);
            dst->n    = it.n;
            dst->k    = it.k;
            const std::int64_t src_elems = std::int64_t(it.src_n) * it.k;
            const std::int64_t elems     = std::int64_t(it.n) * it.k;
            const std::size_t nb         = std::size_t(elems) * sizeof(std::uint16_t);
            tmp_host.resize(std::size_t(elems));
            read_bf16_slices(model, it.srcs, src_elems, tmp_host.data(), bytes_read);
            if (elems > src_elems) {
                std::fill(tmp_host.begin() + src_elems, tmp_host.end(), std::uint16_t{0});
            }
            CUDA_CHECK(cudaMemcpyAsync(d_base + it.data_off, tmp_host.data(), nb,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            h2d_bytes += nb;
        } else {
            auto* dst  = static_cast<F32Weight*>(it.target_ptr);
            dst->data  = reinterpret_cast<const float*>(d_base + it.data_off);
            dst->count = it.n;
            tmp_host.resize(std::size_t(it.n));
            read_bf16_slices(model, it.srcs, it.n, tmp_host.data(), bytes_read);
            tmp_f32.resize(std::size_t(it.n));
            const float bias = (it.kind == DenseKind::F32OnePlus) ? 1.0f : 0.0f;
            for (std::int32_t i = 0; i < it.n; ++i) {
                tmp_f32[std::size_t(i)] = bias + bf16_to_f32(tmp_host[std::size_t(i)]);
            }
            const std::size_t nb = std::size_t(it.n) * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(d_base + it.data_off, tmp_f32.data(), nb,
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            h2d_bytes += nb;
        }
    }
    tmp_host.clear();
    tmp_host.shrink_to_fit();
    tmp_f32.clear();
    tmp_f32.shrink_to_fit();

    if (tp == 1) {
        w.lm_head_ = w.full_lm_head_;
    } else {
        const std::int32_t v_local = kVocab / tp;  // 124160
        const std::size_t row_off  = std::size_t(r) * std::size_t(v_local);
        w.lm_head_.codes           = w.full_lm_head_.codes + row_off * std::size_t(kHidden);
        w.lm_head_.scales          = w.full_lm_head_.scales + row_off;
        w.lm_head_.bf16 =
            w.full_lm_head_.bf16 ? (w.full_lm_head_.bf16 + row_off * std::size_t(kHidden)) : nullptr;
        w.lm_head_.n = v_local;
        w.lm_head_.k = kHidden;
    }

    // 2. Token embedding: place in VRAM when >= 4 GiB headroom remains after dense + experts
    // (eliminates 4x/step PCIe gather latency on 32 GiB GPUs), else host-mapped pinned memory.
    {
        const auto ref = model.at(hfp + "embed_tokens.weight");
        const std::size_t expect_bytes = std::size_t(kVocab) * std::size_t(kHidden) * sizeof(__nv_bfloat16);
        if (ref->dtype != "BF16" || ref->bytes != expect_bytes) {
            throw std::runtime_error("weights: embed_tokens.weight shape/dtype mismatch");
        }
        std::size_t free_vram = 0, total_vram = 0;
        const bool can_vram =
            (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) &&
            (free_vram >= expect_bytes + (4ull << 30));
        if (can_vram) {
            w.embed_dev_ = DeviceBuffer(expect_bytes);
            auto* d_emb  = static_cast<std::uint8_t*>(w.embed_dev_.p);
            const std::size_t chunk_bytes = kStageElems * sizeof(__nv_bfloat16);
            for (std::size_t off = 0; off < expect_bytes; off += chunk_bytes) {
                const std::size_t nb = std::min(chunk_bytes, expect_bytes - off);
                ref.file->read_range(ref->offset + off, nb, h_stage.data());
                CUDA_CHECK(cudaMemcpyAsync(d_emb + off, h_stage.data(), nb,
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                h2d_bytes += nb;
            }
            w.embedding_.host   = nullptr;
            w.embedding_.device = static_cast<const __nv_bfloat16*>(w.embed_dev_.p);
        } else {
            w.embed_ = HostRegion(expect_bytes);
            ref.file->read(*ref.tensor, w.embed_.data());
            if (!w.embed_.register_with_cuda()) {
                throw std::runtime_error("failed to register host embedding table with CUDA");
            }
            w.embedding_.host   = reinterpret_cast<const __nv_bfloat16*>(w.embed_.data());
            w.embedding_.device = static_cast<const __nv_bfloat16*>(w.embed_.device_ptr());
        }
        w.embedding_.rows = kVocab;
        w.embedding_.cols = kHidden;
        bytes_read += expect_bytes;
    }

    // 3. Load 40 main layers' NVFP4 routed experts (interleaving gate/up rows into w13).
    {
        PinnedHostBuffer layer_host(exp_L.total);
        auto* h_layer      = static_cast<std::uint8_t*>(layer_host.data());
        auto* d_exps       = static_cast<std::uint8_t*>(w.experts_.p);
        const int nthreads = std::clamp(options.read_threads, 1, 16);

        const std::int32_t local_inter       = exp_L.inter_dim;  // 512 (TP=1) or 256 (TP=2)
        constexpr std::uint64_t kGateCodeRow  = kHidden / 2;     // 1024 B
        constexpr std::uint64_t kGateScaleRow = kHidden / 16;    // 128 B
        constexpr std::uint64_t kFullGateCode = std::uint64_t(kExpertInter) * kGateCodeRow;
        constexpr std::uint64_t kFullGateScale = std::uint64_t(kExpertInter) * kGateScaleRow;
        const std::uint64_t kGateCodeExp       = std::uint64_t(local_inter) * kGateCodeRow;
        const std::uint64_t kGateScaleExp      = std::uint64_t(local_inter) * kGateScaleRow;
        const std::uint64_t kW13CodeExp        = 2 * kGateCodeExp;
        const std::uint64_t kW13ScaleExp       = 2 * kGateScaleExp;

        constexpr std::uint64_t kFullW2CodeRow  = kExpertInter / 2;   // 256 B
        constexpr std::uint64_t kFullW2ScaleRow = kExpertInter / 16;  // 32 B
        constexpr std::uint64_t kFullW2CodeExp  = std::uint64_t(kHidden) * kFullW2CodeRow;
        constexpr std::uint64_t kFullW2ScaleExp = std::uint64_t(kHidden) * kFullW2ScaleRow;
        const std::uint64_t kLocalW2CodeRow     = std::uint64_t(local_inter / 2);   // 256 or 128
        const std::uint64_t kLocalW2ScaleRow    = std::uint64_t(local_inter / 16);  // 32 or 16
        const std::uint64_t kW2CodeExp          = std::uint64_t(kHidden) * kLocalW2CodeRow;
        const std::uint64_t kW2ScaleExp         = std::uint64_t(kHidden) * kLocalW2ScaleRow;

        for (int l = 0; l < kLayers; ++l) {
            std::atomic<int> next_e{0};
            std::atomic<std::uint64_t> layer_read{0};
            std::exception_ptr err;
            std::mutex err_mu;

            auto* h_w13_c  = h_layer + exp_L.off_w13_codes;
            auto* h_w13_s  = h_layer + exp_L.off_w13_scales;
            auto* h_w13_gf = reinterpret_cast<float*>(h_layer + exp_L.off_w13_gate_f);
            auto* h_w13_uf = reinterpret_cast<float*>(h_layer + exp_L.off_w13_up_f);
            auto* h_w2_c   = h_layer + exp_L.off_w2_codes;
            auto* h_w2_s   = h_layer + exp_L.off_w2_scales;
            auto* h_w2_f   = reinterpret_cast<float*>(h_layer + exp_L.off_w2_f);

            const std::string lpfx = hfp + "layers." + std::to_string(l) + ".mlp.experts.";
            auto worker = [&] {
                std::vector<std::uint8_t> gc(kGateCodeExp), uc(kGateCodeExp);
                std::vector<std::uint8_t> gs(kGateScaleExp), us(kGateScaleExp);
                std::vector<std::uint8_t> w2c_full, w2s_full;
                if (tp > 1) {
                    w2c_full.resize(kFullW2CodeExp);
                    w2s_full.resize(kFullW2ScaleExp);
                }
                std::uint64_t local_bytes = 0;
                try {
                    while (true) {
                        const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                        if (e >= kExperts) break;
                        const std::string ep = lpfx + std::to_string(e) + ".";
                        if (tp == 1) {
                            read_single_u8(model, ep + "gate_proj.weight", kGateCodeExp, gc.data(),
                                           local_bytes);
                            read_single_u8(model, ep + "up_proj.weight", kGateCodeExp, uc.data(),
                                           local_bytes);
                            read_single_u8(model, ep + "gate_proj.weight_scale", kGateScaleExp,
                                           gs.data(), local_bytes);
                            read_single_u8(model, ep + "up_proj.weight_scale", kGateScaleExp,
                                           us.data(), local_bytes);
                        } else {
                            read_range_u8(model, ep + "gate_proj.weight", kFullGateCode,
                                          std::uint64_t(r) * kGateCodeExp, kGateCodeExp, gc.data(),
                                          local_bytes);
                            read_range_u8(model, ep + "up_proj.weight", kFullGateCode,
                                          std::uint64_t(r) * kGateCodeExp, kGateCodeExp, uc.data(),
                                          local_bytes);
                            read_range_u8(model, ep + "gate_proj.weight_scale", kFullGateScale,
                                          std::uint64_t(r) * kGateScaleExp, kGateScaleExp,
                                          gs.data(), local_bytes);
                            read_range_u8(model, ep + "up_proj.weight_scale", kFullGateScale,
                                          std::uint64_t(r) * kGateScaleExp, kGateScaleExp,
                                          us.data(), local_bytes);
                        }
                        h_w13_gf[e] =
                            read_scalar_f32(model, ep + "gate_proj.weight_scale_2", local_bytes);
                        h_w13_uf[e] =
                            read_scalar_f32(model, ep + "up_proj.weight_scale_2", local_bytes);

                        // Interleave gate row i -> 2i, up row i -> 2i+1.
                        std::uint8_t* c_dst = h_w13_c + std::uint64_t(e) * kW13CodeExp;
                        std::uint8_t* s_dst = h_w13_s + std::uint64_t(e) * kW13ScaleExp;
                        for (int row = 0; row < local_inter; ++row) {
                            std::memcpy(c_dst + std::uint64_t(2 * row) * kGateCodeRow,
                                        gc.data() + std::uint64_t(row) * kGateCodeRow, kGateCodeRow);
                            std::memcpy(c_dst + std::uint64_t(2 * row + 1) * kGateCodeRow,
                                        uc.data() + std::uint64_t(row) * kGateCodeRow, kGateCodeRow);
                            std::memcpy(s_dst + std::uint64_t(2 * row) * kGateScaleRow,
                                        gs.data() + std::uint64_t(row) * kGateScaleRow,
                                        kGateScaleRow);
                            std::memcpy(s_dst + std::uint64_t(2 * row + 1) * kGateScaleRow,
                                        us.data() + std::uint64_t(row) * kGateScaleRow,
                                        kGateScaleRow);
                        }

                        if (tp == 1) {
                            read_single_u8(model, ep + "down_proj.weight", kW2CodeExp,
                                           h_w2_c + std::uint64_t(e) * kW2CodeExp, local_bytes);
                            read_single_u8(model, ep + "down_proj.weight_scale", kW2ScaleExp,
                                           h_w2_s + std::uint64_t(e) * kW2ScaleExp, local_bytes);
                        } else {
                            read_single_u8(model, ep + "down_proj.weight", kFullW2CodeExp,
                                           w2c_full.data(), local_bytes);
                            read_single_u8(model, ep + "down_proj.weight_scale", kFullW2ScaleExp,
                                           w2s_full.data(), local_bytes);
                            std::uint8_t* w2c_dst = h_w2_c + std::uint64_t(e) * kW2CodeExp;
                            std::uint8_t* w2s_dst = h_w2_s + std::uint64_t(e) * kW2ScaleExp;
                            for (int row = 0; row < kHidden; ++row) {
                                std::memcpy(
                                    w2c_dst + std::uint64_t(row) * kLocalW2CodeRow,
                                    w2c_full.data() + std::uint64_t(row) * kFullW2CodeRow +
                                        std::uint64_t(r) * kLocalW2CodeRow,
                                    kLocalW2CodeRow);
                                std::memcpy(
                                    w2s_dst + std::uint64_t(row) * kLocalW2ScaleRow,
                                    w2s_full.data() + std::uint64_t(row) * kFullW2ScaleRow +
                                        std::uint64_t(r) * kLocalW2ScaleRow,
                                    kLocalW2ScaleRow);
                            }
                        }
                        h_w2_f[e] =
                            read_scalar_f32(model, ep + "down_proj.weight_scale_2", local_bytes);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err) err = std::current_exception();
                }
                layer_read.fetch_add(local_bytes, std::memory_order_relaxed);
            };
            std::vector<std::thread> pool;
            pool.reserve(std::size_t(nthreads));
            for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
            for (auto& th : pool) th.join();
            if (err) std::rethrow_exception(err);

            std::uint8_t* d_layer = d_exps + std::uint64_t(l) * exp_L.total;
            CUDA_CHECK(
                cudaMemcpyAsync(d_layer, h_layer, exp_L.total, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            w.layers_[std::size_t(l)].experts = bind_experts(d_layer, exp_L);
            bytes_read += layer_read.load();
            h2d_bytes += exp_L.total;
        }
    }

    // 4. Quantize MTP's 256 experts to NVFP4 on GPU (TP=1 only).
    if (has_mtp) {
        auto* d_mtp =
            static_cast<std::uint8_t*>(w.experts_.p) + std::uint64_t(kLayers) * exp_L.total;
        if (model.contains("mtp.layers.0.mlp.experts.gate_up_proj")) {
            constexpr int kBatch = 32;
            {
                const auto ref = model.at("mtp.layers.0.mlp.experts.gate_up_proj");
                const std::uint64_t exp_bytes =
                    std::uint64_t(2 * kExpertInter) * kHidden * sizeof(__nv_bfloat16);
                if (ref->dtype != "BF16" || ref->bytes != std::uint64_t(kExperts) * exp_bytes) {
                    throw std::runtime_error("weights: mtp gate_up_proj shape/dtype mismatch");
                }
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt = std::min(kBatch, kExperts - e0);
                    const std::uint64_t nb = std::uint64_t(cnt) * exp_bytes;
                    ref.file->read_range(ref->offset + std::uint64_t(e0) * exp_bytes, nb,
                                         h_stage.data());
                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, 2 * kExpertInter,
                        kHidden, /*interleave_gate_up=*/true,
                        d_mtp + exp_L.off_w13_codes +
                            std::uint64_t(e0) * (2 * kExpertInter) * (kHidden / 2),
                        d_mtp + exp_L.off_w13_scales +
                            std::uint64_t(e0) * (2 * kExpertInter) * (kHidden / 16),
                        reinterpret_cast<float*>(d_mtp + exp_L.off_w13_gate_f) + e0,
                        stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += nb;
                    h2d_bytes += nb;
                }
                // Same tensor factor for gate and up since gate_up_proj was quantized as one tensor.
                CUDA_CHECK(cudaMemcpyAsync(d_mtp + exp_L.off_w13_up_f,
                                           d_mtp + exp_L.off_w13_gate_f,
                                           std::size_t(kExperts) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            {
                const auto ref = model.at("mtp.layers.0.mlp.experts.down_proj");
                const std::uint64_t exp_bytes =
                    std::uint64_t(kHidden) * kExpertInter * sizeof(__nv_bfloat16);
                if (ref->dtype != "BF16" || ref->bytes != std::uint64_t(kExperts) * exp_bytes) {
                    throw std::runtime_error("weights: mtp down_proj shape/dtype mismatch");
                }
                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt = std::min(kBatch, kExperts - e0);
                    const std::uint64_t nb = std::uint64_t(cnt) * exp_bytes;
                    ref.file->read_range(ref->offset + std::uint64_t(e0) * exp_bytes, nb,
                                         h_stage.data());
                    CUDA_CHECK(cudaMemcpyAsync(d_stage.p, h_stage.data(), nb,
                                               cudaMemcpyHostToDevice, stream));
                    kernels::quantize_bf16_to_nvfp4_experts(
                        static_cast<const __nv_bfloat16*>(d_stage.p), cnt, kHidden, kExpertInter,
                        /*interleave_gate_up=*/false,
                        d_mtp + exp_L.off_w2_codes +
                            std::uint64_t(e0) * kHidden * (kExpertInter / 2),
                        d_mtp + exp_L.off_w2_scales +
                            std::uint64_t(e0) * kHidden * (kExpertInter / 16),
                        reinterpret_cast<float*>(d_mtp + exp_L.off_w2_f) + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += nb;
                    h2d_bytes += nb;
                }
            }
        } else if (model.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight")) {
            const int nthreads = std::clamp(options.read_threads, 1, 16);
            auto quant_mtp_fp8 = [&](const char* proj, std::int32_t n, std::int32_t k,
                                     std::int32_t dst_stride, std::int32_t dst_off,
                                     std::uint8_t* dst_codes, std::uint8_t* dst_scales,
                                     float* dst_factors) {
                constexpr int kBatch              = 64;
                const std::uint64_t code_exp      = std::uint64_t(n) * std::uint64_t(k);
                const std::uint64_t scale_elems   = std::uint64_t(n / 128) * std::uint64_t(k / 128);
                const std::uint64_t scale_exp     = scale_elems * sizeof(float);
                const std::uint64_t dst_n         = std::uint64_t(n) * std::uint64_t(dst_stride);
                const std::uint64_t dst_code_exp  = dst_n * std::uint64_t(k / 2);
                const std::uint64_t dst_scale_exp = dst_n * std::uint64_t(k / 16);
                auto* h_base                      = static_cast<std::uint8_t*>(h_stage.data());
                auto* d_base_stg                  = static_cast<std::uint8_t*>(d_stage.p);

                for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                    const int cnt                 = std::min(kBatch, kExperts - e0);
                    const std::uint64_t codes_nb  = std::uint64_t(cnt) * code_exp;
                    const std::uint64_t scale_off = align_up_u64(codes_nb);
                    const std::uint64_t total_nb  = scale_off + std::uint64_t(cnt) * scale_exp;

                    std::atomic<int> next_i{0};
                    std::atomic<std::uint64_t> batch_read{0};
                    std::exception_ptr err;
                    std::mutex err_mu;
                    auto worker = [&] {
                        std::uint64_t local_bytes = 0;
                        try {
                            while (true) {
                                const int i = next_i.fetch_add(1, std::memory_order_relaxed);
                                if (i >= cnt) break;
                                const std::string pfx = "mtp.layers.0.mlp.experts." +
                                                        std::to_string(e0 + i) + "." + proj + ".";
                                const auto wref = model.at(pfx + "weight");
                                if (wref->dtype != "F8_E4M3" || wref->bytes != code_exp) {
                                    throw std::runtime_error("weights: unexpected MTP FP8 tensor " +
                                                             pfx + "weight");
                                }
                                wref.file->read(*wref.tensor, h_base + std::uint64_t(i) * code_exp);
                                local_bytes += wref->bytes;

                                const auto sref = model.at(pfx + "weight_scale_inv");
                                if (sref->dtype != "F32" || sref->bytes != scale_exp) {
                                    throw std::runtime_error("weights: unexpected MTP FP8 scale " +
                                                             pfx + "weight_scale_inv");
                                }
                                sref.file->read(*sref.tensor,
                                                h_base + scale_off + std::uint64_t(i) * scale_exp);
                                local_bytes += sref->bytes;
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!err) err = std::current_exception();
                        }
                        batch_read.fetch_add(local_bytes, std::memory_order_relaxed);
                    };
                    std::vector<std::thread> pool;
                    pool.reserve(std::size_t(nthreads));
                    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
                    for (auto& th : pool) th.join();
                    if (err) std::rethrow_exception(err);

                    CUDA_CHECK(cudaMemcpyAsync(d_base_stg, h_base, total_nb, cudaMemcpyHostToDevice,
                                               stream));
                    kernels::quantize_fp8_block128_to_nvfp4_experts(
                        d_base_stg, reinterpret_cast<const float*>(d_base_stg + scale_off), cnt, n,
                        k, dst_stride, dst_off, dst_codes + std::uint64_t(e0) * dst_code_exp,
                        dst_scales + std::uint64_t(e0) * dst_scale_exp, dst_factors + e0, stream);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    bytes_read += batch_read.load();
                    h2d_bytes += total_nb;
                }
            };
            quant_mtp_fp8("gate_proj", kExpertInter, kHidden, 2, 0,
                          d_mtp + exp_L.off_w13_codes,
                          d_mtp + exp_L.off_w13_scales,
                          reinterpret_cast<float*>(d_mtp + exp_L.off_w13_gate_f));
            quant_mtp_fp8("up_proj", kExpertInter, kHidden, 2, 1,
                          d_mtp + exp_L.off_w13_codes,
                          d_mtp + exp_L.off_w13_scales,
                          reinterpret_cast<float*>(d_mtp + exp_L.off_w13_up_f));
            quant_mtp_fp8("down_proj", kHidden, kExpertInter, 1, 0,
                          d_mtp + exp_L.off_w2_codes,
                          d_mtp + exp_L.off_w2_scales,
                          reinterpret_cast<float*>(d_mtp + exp_L.off_w2_f));
        } else {
            throw std::runtime_error(
                "weights: unsupported MTP expert layout (expected fused BF16 or per-expert FP8)");
        }
        w.mtp_.experts = bind_experts(d_mtp, exp_L);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    w.stats_.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    w.stats_.bytes_read   = bytes_read;
    w.stats_.h2d_bytes    = h2d_bytes;
    w.stats_.dense_vram   = w.dense_.bytes + w.bf16_.bytes;
    w.stats_.experts_vram = std::uint64_t(kLayers) * exp_L.total;
    w.stats_.mtp_vram     = has_mtp ? exp_L.total : 0;

    spdlog::info("loaded Qwen4-35B-A3B (tp={} rank={}) in {:.2f}s: dense {:.2f} GiB, experts {:.2f} GiB, mtp {:.2f} GiB, embed {:.2f} GiB ({})",
                 tp, r, w.stats_.load_seconds,
                 double(w.stats_.dense_vram) / double(1ull << 30),
                 double(w.stats_.experts_vram) / double(1ull << 30),
                 double(w.stats_.mtp_vram) / double(1ull << 30),
                 double(w.embed_dev_.bytes ? w.embed_dev_.bytes : w.embed_.size()) / double(1ull << 30),
                 w.embed_dev_.bytes ? "vram" : "host");
    return w;
}

void ModelWeights::build_draft_head(const std::vector<std::int32_t>& vocab, cudaStream_t stream,
                                    const SafetensorsModel& sf) {
    if (vocab.empty()) return;
    for (std::int32_t vid : vocab) {
        if (vid < 0 || vid >= kVocab) {
            throw std::out_of_range("build_draft_head: vocab id out of range");
        }
    }
    const std::int32_t rows = static_cast<std::int32_t>(vocab.size());
    const std::uint64_t cb  = align_up_u64(std::uint64_t(rows) * std::uint64_t(kHidden));
    const std::uint64_t sb  = align_up_u64(std::uint64_t(rows) * sizeof(__nv_bfloat16));
    const std::uint64_t vb  = align_up_u64(std::uint64_t(rows) * sizeof(std::int32_t));
    const std::size_t bf16_bytes = has_bf16() ? cb * sizeof(__nv_bfloat16) : 0;
    draft_                  = DeviceBuffer(cb + sb + vb + bf16_bytes);
    auto* base              = static_cast<std::uint8_t*>(draft_.p);
    auto* codes             = base;
    auto* scales            = reinterpret_cast<__nv_bfloat16*>(base + cb);
    auto* d_voc             = reinterpret_cast<std::int32_t*>(base + cb + sb);
    auto* bf16_rows = has_bf16() ? reinterpret_cast<__nv_bfloat16*>(base + cb + sb + vb) : nullptr;
    CUDA_CHECK(cudaMemcpyAsync(d_voc, vocab.data(), std::size_t(rows) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
    if (!bf16_rows) {
        gather_fp8_rows(full_lm_head_.codes, full_lm_head_.scales, d_voc, rows, kHidden, codes,
                        scales, stream);
    } else {
        const auto ref = sf.at("lm_head.weight");
        const std::size_t row_bytes = std::size_t(kHidden) * sizeof(__nv_bfloat16);
        constexpr std::int32_t kChunkRows = 16384;
        const std::int32_t max_chunk      = std::min(rows, kChunkRows);
        PinnedHostBuffer h_buf(std::size_t(max_chunk) * row_bytes);
        auto* h_ptr = static_cast<std::uint8_t*>(h_buf.data());
        for (std::int32_t r0 = 0; r0 < rows; r0 += max_chunk) {
            const std::int32_t cnt = std::min(max_chunk, rows - r0);
            for (std::int32_t i = 0; i < cnt; ++i) {
                const std::int32_t vid = vocab[std::size_t(r0 + i)];
                if (vid < 0 || vid >= kVocab) {
                    throw std::out_of_range("build_draft_head: vocab id out of range");
                }
                ref.file->read_range(ref->offset + std::size_t(vid) * row_bytes, row_bytes,
                                     h_ptr + std::size_t(i) * row_bytes);
            }
            const std::size_t nb = std::size_t(cnt) * row_bytes;
            auto* target         = bf16_rows + std::size_t(r0) * kHidden;
            CUDA_CHECK(cudaMemcpyAsync(target, h_ptr, nb, cudaMemcpyHostToDevice, stream));
            kernels::quantize_bf16_to_fp8_row(
                target, cnt, kHidden,
                codes + std::size_t(r0) * std::size_t(kHidden), scales + r0, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    draft_head_  = {codes, scales, bf16_rows, rows, kHidden};
    draft_vocab_ = d_voc;
}

void ModelWeights::update_fp8_weight(const Fp8Weight& target, const __nv_bfloat16* d_bf16,
                                     cudaStream_t stream) {
    if (!target.codes || !target.scales) {
        throw std::invalid_argument("update_fp8_weight: null target");
    }
    if (target.bf16) {
        CUDA_CHECK(cudaMemcpyAsync(
            const_cast<__nv_bfloat16*>(target.bf16), d_bf16,
            std::size_t(target.n) * std::size_t(target.k) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream));
    }
    kernels::quantize_bf16_to_fp8_row(d_bf16, target.n, target.k,
                                      const_cast<std::uint8_t*>(target.codes),
                                      const_cast<__nv_bfloat16*>(target.scales), stream);
}

void ModelWeights::update_bf16_weight(const Bf16Weight& target, const __nv_bfloat16* d_bf16,
                                      cudaStream_t stream) {
    if (!target.data) {
        throw std::invalid_argument("update_bf16_weight: null target");
    }
    CUDA_CHECK(cudaMemcpyAsync(
        const_cast<__nv_bfloat16*>(target.data), d_bf16,
        std::size_t(target.n) * std::size_t(target.k) * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream));
}

}  // namespace qwengine::model
