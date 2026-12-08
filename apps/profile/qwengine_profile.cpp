// Layer-by-layer CUDA event micro-profiler for Qwen4-35B-A3B decode/verify steps.
// Breaks down exact GPU microseconds per stage (GR, GDN, QSA, MoE, lm_head, MTP) on RTX 5090.

#include "comm/allreduce_kernels.cuh"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/batch_step_runner.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <cuda_runtime.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

struct Timer {
    cudaEvent_t a = nullptr, b = nullptr;
    Timer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~Timer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    template <class Fn>
    double measure_us(cudaStream_t s, Fn&& fn) {
        CUDA_CHECK(cudaEventRecord(a, s));
        fn();
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return double(ms) * 1000.0;
    }
};

uint32_t tp2_ar_slot(int32_t layer_idx, bool is_mlp, int32_t T) {
    const uint32_t id = static_cast<uint32_t>(2 * layer_idx + (is_mlp ? 1 : 0));
    return (T <= 256) ? id : (128u + (id & 1u));
}

void profile_step_breakdown(ModelRuntime& rt, int32_t T, int iters, bool is_prefill = false) {
    cudaStream_t s   = rt.stream();
    Workspace& ws    = rt.ws();
    ModelState& st   = rt.state();
    Forward& fwd     = rt.forward();
    const auto& wts  = rt.weights();
    const int32_t tp = rt.tp_size();

    // Prepare T dummy tokens at current position
    std::vector<int32_t> h_toks(static_cast<std::size_t>(T), 100);
    std::vector<int32_t> h_pos(static_cast<std::size_t>(T));
    for (int32_t i = 0; i < T; ++i) h_pos[std::size_t(i)] = rt.position() + i;
    CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), sizeof(int32_t) * std::size_t(T),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), sizeof(int32_t) * std::size_t(T),
                          cudaMemcpyHostToDevice));
    if (!rt.ple_in_vram()) {
        const auto t_ple0 = std::chrono::steady_clock::now();
        rt.ple_store().gather_tokens(h_toks.data(), T, rt.ngram_history(), rt.ple_staging_host());
        const double ple_host_us =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple0).count() * 1e6;
        if (rt.tp_rank() == 0) {
            std::cout << std::fixed << std::setprecision(1)
                      << "Host PLE mmap gather (T=" << T << "): " << ple_host_us << " us\n";
        }
    }

    StepIo io;
    io.T             = T;
    io.tokens        = ws.tokens;
    io.positions     = ws.positions;
    io.pass          = is_prefill ? Pass::Prefill : (T == 1 ? Pass::Decode : Pass::Verify);
    io.last_position = rt.position() + T - 1;
    io.ple_prev1     = rt.ngram_history().prev1;
    io.ple_prev2     = rt.ngram_history().prev2;

    const int32_t head_rows = is_prefill ? 1 : T;
    const float* x_head     = is_prefill ? (ws.X + std::size_t(T - 1) * dims::kStreamHidden) : ws.X;

    Timer timer;
    std::map<std::string, double> us;

    // Warmup 2 full passes
    for (int w = 0; w < 2; ++w) {
        fwd.embed(io, s);
        fwd.all_layers(io, s);
        fwd.final_mixer(wts.mixer(), x_head, head_rows, ws.mix, s);
        fwd.lm_head(ws.mix, head_rows, ws.logits, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    if (is_prefill) {
        double e2e_us = 0.0;
        for (int it = 0; it < iters; ++it) {
            e2e_us += timer.measure_us(s, [&] {
                fwd.embed(io, s);
                fwd.all_layers(io, s);
                fwd.final_mixer(wts.mixer(), x_head, head_rows, ws.mix, s);
                fwd.lm_head(ws.mix, head_rows, ws.logits, s);
            });
        }
        e2e_us /= double(iters);
        if (rt.tp_rank() == 0) {
            std::cout << std::fixed << std::setprecision(1)
                      << "\nE2E Prefill (T=" << T << ", tp=" << tp << ", pos=" << rt.position()
                      << ", avg over " << iters << " iters): " << e2e_us << " us/chunk ("
                      << (double(T) * 1e6 / e2e_us) << " tok/s)\n";
        }
    }

    auto fp8       = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto bf16      = [](const Bf16Weight& w) -> k::Bf16Weight { return {w.data, w.n, w.k}; };
    auto dense_fp8 = [&](const __nv_bfloat16* x, const Fp8Weight& w,
                         const k::LinearEpilogueParams& ep) {
        const k::Fp8LinearPath path =
            !k::linear_fp8_has_a8(w.n, w.k) ? k::Fp8LinearPath::Auto : rt.options().fp8_path;
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, path);
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, const Bf16Weight& w,
                          const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, T, bf16(w), ep, fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes,
                       s);
    };

    const int32_t conv_c       = k::gdn_dims::conv_channels(tp);
    const int32_t qkvz_ld      = k::gdn_dims::qkvz_ld(tp);
    const bool use_prefill_moe = is_prefill || (T > k::kMoeDecodeMaxTokens);
    const bool use_gr_down_f   = (T <= k::kGrNormDownMaxTokens);
    const bool fuse_tp2_norm   = (tp == 2) && (T > k::kGrNormDownMaxTokens);
    const int32_t max_blocks   = is_prefill ? std::max<int32_t>(1, (io.last_position + 1) / 4)
                                            : st.max_blocks();

    for (int it = 0; it < iters; ++it) {
        us["01_embed"] += timer.measure_us(s, [&] { fwd.embed(io, s); });

        bool have_attn_norm = false;
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const LayerWeights& L = wts.layer(l);
            if (l == dims::kPleLayer) {
                us["02_ple_L1"] += timer.measure_us(s, [&] {
                    const PleWeights& pw = wts.ple();
                    if (fwd.context().ple_device_table.data != nullptr) {
                        k::ple_gather_dequant(fwd.context().ple_device_table, io.tokens, T, nullptr,
                                              io.ple_prev1, io.ple_prev2, ws.E, s);
                    } else {
                        k::ple_dequant(rt.ple_staging_device(), T, rt.ple_store().weight_scale(),
                                       ws.E, s);
                    }
                    dense_fp8(ws.E, pw.key, k::linear_store_bf16(ws.K));
                    dense_fp8(ws.E, pw.value, k::linear_store_bf16(ws.V));
                    const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data,
                                              pw.norm_conv.data, pw.conv.data};
                    k::ple_mix(ws.X, ws.K, ws.V, mw, st.ple_conv_state(), ws.c_record, T,
                               io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
                });
            }

            // Attention GR read
            if (use_gr_down_f) {
                us["03a_attn_gr_down_x40"] += timer.measure_us(s, [&] {
                    k::gr_norm_down(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                                    L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj,
                                    ws.r, s);
                });
            } else {
                if (!have_attn_norm) {
                    us["03a_attn_gr_norm"] += timer.measure_us(s, [&] {
                        k::gr_norm(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data, ws.Xn,
                                   ws.inj, s);
                    });
                }
                us["03b_attn_gr_down_x40"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.Xn, L.attn_gr.down, k::linear_silu_quarter(ws.r));
                });
            }
            us["03c_attn_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            if (L.qsa) {
                const QsaWeights& qw     = L.attn;
                const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                us["06_qsa_qkv_idx_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, qw.qkv, k::linear_store_bf16(ws.qkv));
                    dense_bf16(ws.mix, qw.idx_qk, k::linear_store_bf16(ws.idx));
                });
                us["07_qsa_rope_kv_idxprep_x10"] += timer.measure_us(s, [&] {
                    k::qsa_qk_norm_rope_kv_append(qst.kv, ws.qkv, qw.q_norm.data, qw.k_norm.data,
                                                  io.positions, T, ws.q, ws.k, s);
                    k::indexer_prepare(ws.idx, io.positions, T, qw.idx_q_norm.data,
                                       qw.idx_k_norm.data, qst.ring, qst.block_keys, ws.q_idx, s);
                });
                us["08a_qsa_idx_score_x10"] += timer.measure_us(s, [&] {
                    k::indexer_score_topk(ws.q_idx, qst.block_keys, io.positions, T, max_blocks,
                                          ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts,
                                          s);
                });
                us["08b_qsa_attention_x10"] += timer.measure_us(s, [&] {
                    k::qsa_attention(qst.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T,
                                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
                });
                if (tp == 1) {
                    us["09_qsa_oproj_x10"] += timer.measure_us(s, [&] {
                        dense_fp8(ws.attn, qw.o, k::linear_gr_write(ws.X, ws.inj));
                    });
                } else {
                    const uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/false, T);
                    const auto h        = rt.comm()->device_handle();
                    auto* tx_ptr        = h.tx_buf_as<__nv_bfloat16>(slot);
                    us["09a_qsa_oproj_x10"] += timer.measure_us(s, [&] {
                        dense_fp8(ws.attn, qw.o, k::linear_store_bf16(tx_ptr));
                    });
                    us["09b_qsa_ar_x10"] += timer.measure_us(s, [&] {
                        if (fuse_tp2_norm) {
                            const comm::GrNormNextParams np{L.mlp_gr.hc_norm.data,
                                                            L.mlp_gr.inject.data, ws.Xn, ws.inj};
                            comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj,
                                                                     ws.X, T, np);
                        } else {
                            comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, ws.X,
                                                                T);
                        }
                    });
                }
            } else {
                const GdnWeights& gw = L.gdn;
                const int32_t gi     = dims::gdn_index(l);
                us["04a_gdn_qkvz_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, gw.qkvz, k::linear_store_bf16(ws.qkvz));
                });
                us["04b_gdn_ab_x30"] += timer.measure_us(s, [&] {
                    dense_bf16(ws.mix, gw.ab, k::linear_store_f32(ws.ab));
                });
                us["05a_gdn_conv_gate_x30"] += timer.measure_us(s, [&] {
                    if (is_prefill) {
                        k::gdn_conv_prefill(ws.qkvz, gw.conv.data, st.gdn_conv(gi),
                                            st.gdn_conv(gi), ws.conv_out, T, s, tp);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s,
                                      tp);
                    } else if (T == 1) {
                        k::gdn_conv_decode(ws.qkvz, gw.conv.data, st.gdn_pool(), gi,
                                           st.gdn_control(), ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s,
                                      tp);
                    } else {
                        k::gdn_conv_record(ws.qkvz, gw.conv.data, st.gdn_pool(), gi,
                                           st.gdn_control(), st.gdn_records(), T, ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s,
                                      tp);
                    }
                });
                us["05b_gdn_rec_core_x30"] += timer.measure_us(s, [&] {
                    if (is_prefill) {
                        k::gdn_prefill(ws.conv_out, ws.g, ws.beta, st.gdn_recurrent(gi),
                                       st.gdn_recurrent(gi), ws.core, T, ws.gdn_ws, ws.gdn_ws_bytes,
                                       s, tp);
                    } else if (T == 1) {
                        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi,
                                                st.gdn_control(), ws.core, s);
                    } else {
                        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi,
                                                st.gdn_control(), st.gdn_records(), T, ws.core, s);
                    }
                });
                us["05c_gdn_out_norm_x30"] += timer.measure_us(s, [&] {
                    k::gdn_out_norm(ws.core, ws.qkvz + conv_c, qkvz_ld, gw.norm.data, ws.normed, T,
                                    s, tp);
                });
                if (tp == 1) {
                    us["05b_gdn_outproj_x30"] += timer.measure_us(s, [&] {
                        dense_fp8(ws.normed, gw.out, k::linear_gr_write(ws.X, ws.inj));
                    });
                } else {
                    const uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/false, T);
                    const auto h        = rt.comm()->device_handle();
                    auto* tx_ptr        = h.tx_buf_as<__nv_bfloat16>(slot);
                    us["05b_gdn_outproj_x30"] += timer.measure_us(s, [&] {
                        dense_fp8(ws.normed, gw.out, k::linear_store_bf16(tx_ptr));
                    });
                    us["05c_gdn_ar_x30"] += timer.measure_us(s, [&] {
                        if (fuse_tp2_norm) {
                            const comm::GrNormNextParams np{L.mlp_gr.hc_norm.data,
                                                            L.mlp_gr.inject.data, ws.Xn, ws.inj};
                            comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj,
                                                                     ws.X, T, np);
                        } else {
                            comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, ws.X,
                                                                T);
                        }
                    });
                }
            }

            // MLP GR read
            if (use_gr_down_f) {
                us["10a_mlp_gr_down_x40"] += timer.measure_us(s, [&] {
                    k::gr_norm_down(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                    L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r,
                                    s);
                });
            } else {
                if (!fuse_tp2_norm) {
                    us["10a_mlp_gr_norm_x40"] += timer.measure_us(s, [&] {
                        k::gr_norm(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data, ws.Xn,
                                   ws.inj, s);
                    });
                }
                us["10b_mlp_gr_down_x40"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.Xn, L.mlp_gr.down, k::linear_silu_quarter(ws.r));
                });
            }
            us["10c_mlp_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            // MoE breakdown
            us["11a_router_gemm_x40"] += timer.measure_us(s, [&] {
                dense_bf16(ws.mix, L.moe.router, k::linear_store_f32(ws.router));
            });
            us["12_moe_shared_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.mix, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
                dense_fp8(ws.shared_h, L.moe.shared_down,
                          k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts,
                                                 dims::kRouterStride));
            });

            const bool fuse_next_attn =
                (l + 1 < dims::kLayers) && (l + 1 != dims::kPleLayer) &&
                (fuse_tp2_norm || (tp == 1 && is_prefill && T > k::kGrNormDownMaxTokens));
            if (tp == 1) {
                if (use_prefill_moe) {
                    us["13_moe_prefill_x40"] += timer.measure_us(s, [&] {
                        k::MoeNextGrNorm next{};
                        const k::MoeNextGrNorm* next_ptr = nullptr;
                        if (fuse_next_attn) {
                            const GrWeights& ng = wts.layer(l + 1).attn_gr;
                            next.hc_norm        = ng.hc_norm.data;
                            next.inject         = ng.inject.data;
                            next.Xn             = ws.Xn;
                            next.inj_out        = ws.inj;
                            next_ptr            = &next;
                        }
                        k::moe_prefill(ws.mix, ws.router, dims::kRouterStride, T, L.experts,
                                       ws.y_shared, ws.inj, ws.X, ws.moe_prefill, s, next_ptr);
                    });
                } else {
                    us["11b_moe_route_x40"] += timer.measure_us(s, [&] {
                        k::moe_route_decode(ws.router, dims::kRouterStride, T, ws.moe_decode.idx,
                                            ws.moe_decode.wts, s);
                    });
                    us["13_moe_up_x40"] += timer.measure_us(s, [&] {
                        k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act,
                                         false, s);
                    });
                    us["14_moe_down_x40"] += timer.measure_us(s, [&] {
                        k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx,
                                                   ws.moe_decode.wts, L.experts, ws.y_shared,
                                                   ws.inj, ws.X, false, s);
                    });
                }
            } else {
                const uint32_t slot = tp2_ar_slot(l, /*is_mlp=*/true, T);
                const auto h        = rt.comm()->device_handle();
                auto* tx_ptr        = h.tx_buf_as<__nv_bfloat16>(slot);
                if (use_prefill_moe) {
                    us["13_moe_prefill_x40"] += timer.measure_us(s, [&] {
                        k::moe_prefill(ws.mix, ws.router, dims::kRouterStride, T, L.experts,
                                       ws.y_shared, nullptr, nullptr, ws.moe_prefill, s, nullptr,
                                       tx_ptr);
                    });
                } else {
                    us["11b_moe_route_x40"] += timer.measure_us(s, [&] {
                        k::moe_route_decode(ws.router, dims::kRouterStride, T, ws.moe_decode.idx,
                                            ws.moe_decode.wts, s);
                    });
                    us["13_moe_up_x40"] += timer.measure_us(s, [&] {
                        k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act,
                                         false, s);
                    });
                    us["14a_moe_down_partial_x40"] += timer.measure_us(s, [&] {
                        k::moe_down_combine_decode_partial(ws.moe_decode.act, T, ws.moe_decode.idx,
                                                           ws.moe_decode.wts, L.experts,
                                                           ws.y_shared, tx_ptr, false, s);
                    });
                }
                us["14b_moe_ar_x40"] += timer.measure_us(s, [&] {
                    if (fuse_next_attn) {
                        const GrWeights& ng = wts.layer(l + 1).attn_gr;
                        const comm::GrNormNextParams np{ng.hc_norm.data, ng.inject.data, ws.Xn,
                                                        ws.inj};
                        comm::launch_tp2_allreduce_gr_write_norm(s, h, slot, tx_ptr, ws.inj, ws.X,
                                                                 T, np);
                    } else {
                        comm::launch_tp2_allreduce_gr_write(s, h, slot, tx_ptr, ws.inj, ws.X, T);
                    }
                });
            }
            have_attn_norm = fuse_next_attn;
        }

        us["15_final_mixer"] += timer.measure_us(s, [&] {
            fwd.final_mixer(wts.mixer(), x_head, head_rows, ws.mix, s);
        });
        us["16_lm_head"] += timer.measure_us(s, [&] {
            fwd.lm_head(ws.mix, head_rows, ws.logits, s);
        });
        if (!is_prefill && tp == 2) {
            const int32_t v_local = dims::kVocab / tp;
            const int32_t v_off   = rt.tp_rank() * v_local;
            constexpr int32_t kK  = 20;
            us["16b_tp2_local_topk"] += timer.measure_us(s, [&] {
                k::head_local_topk(ws.logits, head_rows, v_local, v_off, kK, nullptr, nullptr,
                                   ws.local_topk, s, nullptr,
                                   static_cast<unsigned long long*>(ws.sample_ws));
            });
            us["16c_tp2_exchange_topk"] += timer.measure_us(s, [&] {
                comm::launch_tp2_exchange_topk(
                    s, rt.comm()->device_handle(), 80u,
                    reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                    reinterpret_cast<comm::TopKPair*>(ws.peer_topk), head_rows, kK);
            });
        }
        if (!is_prefill) {
            if (wts.draft_head().codes) {
                us["17_draft_head_x3"] += timer.measure_us(s, [&] {
                    fwd.draft_head(ws.mix, 1, ws.logits, s);
                    fwd.draft_head(ws.mix, 1, ws.logits, s);
                    fwd.draft_head(ws.mix, 1, ws.logits, s);
                });
            } else if (rt.options().mtp) {
                us["17_mtp_lm_head_x3"] += timer.measure_us(s, [&] {
                    fwd.lm_head(ws.mix, T, ws.logits, s);
                    fwd.lm_head(ws.mix, 1, ws.logits, s);
                    fwd.lm_head(ws.mix, 1, ws.logits, s);
                });
            }
        }
        if (rt.has_dflash()) {
            const auto& df      = rt.dflash_weights();
            const auto& cfg     = df.config();
            constexpr int32_t B = k::kDflashBlockSize;
            constexpr int32_t S = k::kDflashDraftSlots;
            us["19_df_ctx_mat"] += timer.measure_us(s, [&] {
                fwd.dflash_context_materialize(T, nullptr, nullptr, rt.position(), s);
            });
            if (!is_prefill) {
                // Measure individual DFlash2 block stages
                int32_t h_anc = 100, h_fr = rt.position() + T;
                CUDA_CHECK(cudaMemcpy(ws.tokens, &h_anc, 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(ws.positions, &h_fr, 4, cudaMemcpyHostToDevice));
                us["20_df_embed"] += timer.measure_us(s, [&] {
                    k::dflash_embed_block(wts.embedding().device, ws.tokens, cfg.mask_token_id,
                                          df.layer(0).input_layernorm, B, cfg.rms_norm_eps,
                                          ws.dflash_x, ws.dflash_n, ws.positions, nullptr,
                                          ws.dflash_frontier, s);
                });
                for (int32_t l = 0; l < k::kDflashLayers; ++l) {
                    const auto& L = df.layer(l);
                    us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                        k::linear_fp8(ws.dflash_n, B, fp8(L.attention_conv.kernel_projection),
                                      k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj,
                                               L.attention_conv.base_kernel, B, ws.dflash_conv_in,
                                               s);
                    });
                    us["22_df_qkv_rope_x5"] += timer.measure_us(s, [&] {
                        k::linear_fp8(ws.dflash_conv_in, B, fp8(L.qkv_proj),
                                      k::linear_store_bf16(ws.dflash_qkv), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                        k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm,
                                               ws.dflash_frontier, B, cfg.rms_norm_eps, ws.dflash_q,
                                               ws.dflash_k, ws.dflash_v, s);
                    });
                    us["23_df_swa_attn_x5"] += timer.measure_us(s, [&] {
                        k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                                st.dflash_k_ring(l), st.dflash_v_ring(l),
                                                ws.dflash_frontier, B, cfg.sliding_window,
                                                k::kDflashRingCapacity, cfg.is_causal,
                                                ws.dflash_attn_out, ws.dflash_attn_ws, s);
                    });
                    us["24_df_oproj_fin_x5"] += timer.measure_us(s, [&] {
                        k::linear_fp8(ws.dflash_attn_out, B, fp8(L.o_proj),
                                      k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                        k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                          L.attention_conv.base_kernel, ws.dflash_x,
                                                          L.post_attention_layernorm, B, 0,
                                                          cfg.rms_norm_eps, ws.dflash_n, s);
                    });
                    us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                        k::linear_fp8(ws.dflash_n, B, fp8(L.mlp_conv.kernel_projection),
                                      k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                        k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj,
                                               L.mlp_conv.base_kernel, B, ws.dflash_conv_in, s);
                    });
                    us["25_df_mlp_x5"] += timer.measure_us(s, [&] {
                        k::linear_fp8(ws.dflash_conv_in, B, fp8(L.gate_up_proj),
                                      k::linear_swiglu(ws.dflash_mlp_h), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                        k::linear_fp8(ws.dflash_mlp_h, B, fp8(L.down_proj),
                                      k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                      ws.linear_ws_bytes, s, rt.options().fp8_path);
                        const bool last = (l + 1 == k::kDflashLayers);
                        k::dflash_conv_finish_add_rmsnorm(
                            ws.dflash_sub_out, ws.dflash_conv_proj, L.mlp_conv.base_kernel,
                            ws.dflash_x, last ? df.norm() : df.layer(l + 1).input_layernorm, B,
                            last ? 1 : 0, cfg.rms_norm_eps, ws.dflash_n, s);
                    });
                }
                const bool use_short =
                    (tp > 1) || (rt.options().dflash_use_draft_head && wts.draft_head().codes);
                const int32_t vocab = use_short ? wts.draft_head().n : dims::kVocab;
                us["26_df_head_x7"] += timer.measure_us(s, [&] {
                    if (use_short) fwd.draft_head(ws.dflash_n, S, ws.logits, s);
                    else fwd.lm_head(ws.dflash_n, S, ws.logits, s);
                });
                us["27_df_topk16_sel"] += timer.measure_us(s, [&] {
                    k::dflash_topk16(ws.logits, S, vocab, use_short ? wts.draft_vocab() : nullptr,
                                     ws.dflash_topk_ws, ws.dflash_topk_vals, ws.dflash_topk_ids, s);
                    k::linear_bf16(ws.dflash_n, S, bf16(df.selector().hidden_projection),
                                   k::linear_store_f32(ws.dflash_g), fwd.context().cublas,
                                   ws.linear_ws, ws.linear_ws_bytes, s);
                });
            }
        }
        if (!is_prefill && rt.options().mtp) {
            us["18_mtp_layer_x3"] += timer.measure_us(s, [&] {
                StepIo mio = io;
                fwd.mtp_layer(ws.X, mio, s);
                StepIo aio = io;
                aio.T      = 1;
                aio.pass   = Pass::Decode;
                fwd.mtp_layer(ws.X, aio, s);
                fwd.mtp_layer(ws.X, aio, s);
            });
        }
    }

    double total = 0.0;
    for (auto& [name, val] : us) {
        val /= double(iters);
        total += val;
    }
    if (rt.tp_rank() == 0) {
        std::cout << "\n=== Serialized Stage Breakdown (" << (is_prefill ? "Prefill " : "")
                  << "T=" << T << ", tp=" << tp << ", pos=" << rt.position() << ", avg over "
                  << iters << " iters) ===\n";
        for (const auto& [name, val] : us) {
            std::cout << "  " << std::left << std::setw(28) << name << std::right << std::fixed
                      << std::setprecision(1) << std::setw(8) << val << " us"
                      << " (" << std::setw(5) << (100.0 * val / total) << "%)\n";
        }
        if (is_prefill) {
            std::cout << "  " << std::left << std::setw(28) << "SUM (serialized)" << std::right
                      << std::setw(8) << total << " us (" << std::setprecision(1)
                      << (double(T) * 1e6 / total) << " tok/s)\n";
        } else {
            std::cout << "  " << std::left << std::setw(28) << "SUM (serialized)" << std::right
                      << std::setw(8) << total << " us (" << std::setprecision(1) << (1e6 / total)
                      << " steps/s)\n";
        }
    }
}

void profile_batch_matrix(ModelRuntime& rt, int32_t ctx_pos, int iters) {
    cudaStream_t s = rt.stream();
    const int32_t max_b = rt.state().max_running();
    BatchStepRunner runner(rt, /*use_graphs=*/true);

    // Prepare dummy paged block tables for all active slots 0..max_b-1 up to ctx_pos + 1024 tokens.
    const int32_t pages_per_seq = std::max<int32_t>(1, (ctx_pos + 1024 + 63) / 64);
    const int32_t total_pages   = rt.state().kv_pages();
    for (int32_t slot = 0; slot < max_b; ++slot) {
        std::vector<int32_t> bt(static_cast<std::size_t>(pages_per_seq));
        for (int32_t p = 0; p < pages_per_seq; ++p) {
            bt[static_cast<std::size_t>(p)] = (slot * pages_per_seq + p) % total_pages;
        }
        rt.state().upload_block_table(slot, bt, 0, s);
        runner.reset_slot(slot, io::NgramHistory::start(dims::kEosToken), s);
        // Seed 512 out-of-draft-vocab supplement tokens per slot to profile realistic supplement cost.
        std::vector<int32_t> supp_seed(k::kDflashMaxSupplement);
        for (int32_t j = 0; j < k::kDflashMaxSupplement; ++j) {
            supp_seed[static_cast<std::size_t>(j)] = 60000 + ((slot * 17 + j * 13) % 100000);
        }
        runner.note_slot_tokens(slot, supp_seed);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));

    // Re-seed full 7-slot drafts before each (B, T) pair so T=2..8 always measures the true width.
    auto reseed_drafts = [&]() {
        std::vector<BatchStepRunner::PrefillDraftItem> items(static_cast<std::size_t>(max_b));
        for (int32_t slot = 0; slot < max_b; ++slot) {
            items[static_cast<std::size_t>(slot)].active_slot   = slot;
            items[static_cast<std::size_t>(slot)].first_token   = 100 + slot;
            items[static_cast<std::size_t>(slot)].prompt_len    = ctx_pos;
            items[static_cast<std::size_t>(slot)].enable_dflash = rt.has_dflash();
        }
        runner.draft_after_prefill_batch(items, s);
    };
    reseed_drafts();

    if (rt.tp_rank() == 0) {
        std::cout << "\n=== Batched CUDA-Graph L(B, T) Matrix (pos=" << ctx_pos
                  << ", tp=" << rt.tp_size()
                  << ", supp=" << (runner.supplement_enabled() ? "on" : "off") << ") ===\n";
    }
    const int32_t bs[] = {1, 2, 4, 8, 16, 24};
    const int32_t ts[] = {1, 2, 3, 4, 5, 6, 8};
    for (int32_t B : bs) {
        if (B > max_b) continue;
        for (int32_t T : ts) {
            if (T > 1 && !rt.has_dflash()) continue;
            if (B >= 16 && T > 6) continue;
            if (T > 1) reseed_drafts();
            std::vector<BatchDecodeEntry> entries(static_cast<std::size_t>(B));
            for (int32_t b = 0; b < B; ++b) {
                entries[static_cast<std::size_t>(b)].active_slot   = b;
                entries[static_cast<std::size_t>(b)].position      = ctx_pos;
                entries[static_cast<std::size_t>(b)].anchor        = 100 + b;
                entries[static_cast<std::size_t>(b)].spec_width    = T;
                entries[static_cast<std::size_t>(b)].enable_dflash = (T > 1) && rt.has_dflash();
                entries[static_cast<std::size_t>(b)].seq_step      = 1u;
            }
            // Warmup 5 iters
            for (int w = 0; w < 5; ++w) (void)runner.step(entries, /*defer_tail=*/false);
            double sum_s = 0.0;
            const int n_run = std::max(iters, 15);
            for (int it = 0; it < n_run; ++it) {
                auto out = runner.step(entries, /*defer_tail=*/false);
                sum_s += out[0].seconds;
            }
            const double us_step = (sum_s / double(n_run)) * 1e6;
            if (rt.tp_rank() == 0) {
                std::cout << std::fixed << std::setprecision(1)
                          << "  B=" << std::setw(2) << B << " T=" << T
                          << " (M=" << std::setw(3) << (B * T) << "): "
                          << std::setw(8) << us_step << " us/step ("
                          << std::setw(7) << (double(B) * 1e6 / us_step) << " seq-steps/s)\n";
            }
        }
    }

    // Per-stage CUDA event breakdown at B=1 T=8, B=4 T=4, B=16 T=4, B=24 T=4.
    const std::pair<int32_t, int32_t> stage_cases[] = {{1, 8}, {4, 4}, {16, 4}, {24, 4}};
    Timer timer;
    Workspace& ws  = rt.ws();
    ModelState& st = rt.state();
    Forward& fwd   = rt.forward();
    const auto& df = rt.dflash_weights();
    const auto& wts = rt.weights();
    const int32_t v_local = dims::kVocab / rt.tp_size();
    const int32_t v_off   = rt.tp_rank() * v_local;

    for (const auto& [B, T] : stage_cases) {
        if (B > max_b) continue;
        const int32_t M     = B * T;
        const int32_t slots = (B == 1) ? 7 : 3;
        const int32_t kBlk  = df.config().is_causal ? (1 + slots) : k::kDflashBlockSize;

        std::vector<int32_t> h_slots(B), h_pos0(B, ctx_pos), h_cnt(B, T), h_anc(B, 100);
        std::vector<uint32_t> h_seq(B, 1u);
        std::vector<k::SamplingConfig> h_cfg(B);
        std::vector<k::SamplingConfig> h_rcfg(M);
        std::vector<int32_t> h_toks(M, 100), h_pos(M, ctx_pos);
        std::vector<int32_t> h_supp(k::kDflashMaxSupplement);
        for (int32_t b = 0; b < B; ++b) {
            h_slots[b] = b;
            for (int32_t t = 0; t < T; ++t) h_pos[b * T + t] = ctx_pos + t;
        }
        for (int32_t j = 0; j < k::kDflashMaxSupplement; ++j) h_supp[j] = 60000 + j * 13;
        int32_t h_scnt = k::kDflashMaxSupplement;

        DeviceBuffer d_slots(B * 4), d_pos0(B * 4), d_cnt(B * 4), d_anc(B * 4), d_seq(B * 4),
            d_cfg(B * sizeof(k::SamplingConfig)), d_rcfg(M * sizeof(k::SamplingConfig)),
            d_drafts(B * 7 * 4), d_dists(B * 7 * sizeof(k::DraftDistribution));
        d_slots.copy_from_host(h_slots.data(), d_slots.bytes);
        d_pos0.copy_from_host(h_pos0.data(), d_pos0.bytes);
        d_cnt.copy_from_host(h_cnt.data(), d_cnt.bytes);
        d_anc.copy_from_host(h_anc.data(), d_anc.bytes);
        d_seq.copy_from_host(h_seq.data(), d_seq.bytes);
        d_cfg.copy_from_host(h_cfg.data(), d_cfg.bytes);
        d_rcfg.copy_from_host(h_rcfg.data(), d_rcfg.bytes);
        CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), M * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), M * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.dflash_supp_ids, h_supp.data(), k::kDflashMaxSupplement * 4,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ws.dflash_supp_count, &h_scnt, 4, cudaMemcpyHostToDevice));

        BatchStepIo bio;
        bio.B                 = B;
        bio.T_per_seq         = T;
        bio.tokens            = ws.tokens;
        bio.positions         = ws.positions;
        bio.active_slots      = static_cast<const int32_t*>(d_slots.p);
        bio.block_tables      = st.block_tables_dev();
        bio.max_pages_per_seq = st.max_pages_per_seq();
        bio.ple_history_dev   = st.ple_history_dev();
        bio.is_verify         = (T > 1);
        bio.capture_dflash    = rt.has_dflash();

        std::map<std::string, double> us;
        const int n_it = std::max(iters, 8);
        for (int it = 0; it < n_it; ++it) {
            us["01_batched_step_40L_lmhead"] += timer.measure_us(s, [&] { fwd.batched_step(bio, s); });
            us["01a_qsa_idx_score_x10"] += timer.measure_us(s, [&] {
                for (int32_t l = 0; l < dims::kLayers; ++l) {
                    if (!wts.layer(l).qsa) continue;
                    const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                    k::indexer_score_topk_batched(ws.q_idx, qst.block_keys, bio.positions,
                                                  bio.block_tables, bio.max_pages_per_seq, B, T,
                                                  st.max_blocks(), ws.score_ws, ws.score_ws_bytes,
                                                  ws.selected, ws.counts, s);
                }
            });
            us["01b_qsa_attn_batched_x10"] += timer.measure_us(s, [&] {
                for (int32_t l = 0; l < dims::kLayers; ++l) {
                    if (!wts.layer(l).qsa) continue;
                    const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                    k::qsa_attention_batched(qst.kv, ws.q, ws.qkv, bio.positions, ws.selected,
                                             ws.counts, bio.block_tables, bio.max_pages_per_seq, B,
                                             T, ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
                }
            });
            us["01c_gdn_conv_rec_x30"] += timer.measure_us(s, [&] {
                for (int32_t l = 0; l < dims::kLayers; ++l) {
                    if (wts.layer(l).qsa) continue;
                    const int32_t gi = dims::gdn_index(l);
                    k::gdn_conv_record_batched(ws.qkvz, wts.layer(l).gdn.conv.data, st.gdn_pool(0),
                                               gi, B, T, bio.active_slots, st.gdn_records(0),
                                               ws.conv_out, s);
                    k::gdn_recurrent_record_batched(ws.conv_out, ws.g, ws.beta, st.gdn_pool(0), gi,
                                                    B, T, bio.active_slots, st.gdn_records(0),
                                                    ws.core, s);
                }
            });
            us["01d_lm_head"] += timer.measure_us(s, [&] {
                fwd.lm_head(ws.mix, M, ws.logits, s);
            });
            us["01e_ple_gather_mix"] += timer.measure_us(s, [&] {
                const PleWeights& pw = wts.ple();
                if (fwd.context().ple_device_table.data != nullptr) {
                    k::ple_gather_dequant_batched(fwd.context().ple_device_table, bio.tokens, B, T,
                                                  bio.ple_history_dev, ws.E, s, bio.active_slots);
                }
                const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data,
                                          pw.conv.data};
                k::ple_mix_batched(ws.X, ws.K, ws.V, mw, st.ple_conv_state_pool(), ws.c_record,
                                   bio.active_slots, B, T, false, ws.ple_ws, ws.ple_ws_bytes, s);
            });
            us["02_head_local_topk"] += timer.measure_us(s, [&] {
                k::head_local_topk_batched(ws.logits, M, v_local, v_off, 20,
                                           static_cast<const k::SamplingConfig*>(d_rcfg.p), nullptr,
                                           ws.local_topk, s, nullptr, T,
                                           static_cast<unsigned long long*>(ws.sample_ws));
            });
            if (rt.tp_size() > 1) {
                us["03_tp2_exchange_topk"] += timer.measure_us(s, [&] {
                    comm::launch_tp2_exchange_topk(
                        s, rt.comm()->device_handle(), 80u,
                        reinterpret_cast<const comm::TopKPair*>(ws.local_topk),
                        reinterpret_cast<comm::TopKPair*>(ws.peer_topk), M, 20);
                });
            }
            us["04_gdn_fold_batched"] += timer.measure_us(s, [&] {
                k::gdn_fold_batched(st.gdn_pool(0), st.gdn_records(0), B, T,
                                    static_cast<const int32_t*>(d_slots.p),
                                    static_cast<const int32_t*>(d_cnt.p), s, 0);
            });
            us["05_ple_fold_batched"] += timer.measure_us(s, [&] {
                k::ple_fold_batched(st.ple_conv_state_pool(), ws.c_record,
                                    static_cast<const int32_t*>(d_slots.p),
                                    static_cast<const int32_t*>(d_cnt.p), B, T, s, T);
            });
            if (rt.has_dflash()) {
                us["06_df_ctx_mat"] += timer.measure_us(s, [&] {
                    fwd.batched_dflash_context_materialize(B, T,
                                                           static_cast<const int32_t*>(d_slots.p),
                                                           static_cast<const int32_t*>(d_pos0.p),
                                                           static_cast<const int32_t*>(d_cnt.p), s);
                });
                us["07_df_draft_total"] += timer.measure_us(s, [&] {
                    fwd.batched_dflash_draft(B, static_cast<const int32_t*>(d_slots.p),
                                             static_cast<const int32_t*>(d_anc.p),
                                             static_cast<const int32_t*>(d_pos0.p),
                                             static_cast<const int32_t*>(d_cnt.p),
                                             static_cast<const uint32_t*>(d_seq.p),
                                             static_cast<const k::SamplingConfig*>(d_cfg.p),
                                             static_cast<int32_t*>(d_drafts.p),
                                             static_cast<k::DraftDistribution*>(d_dists.p),
                                             rt.options().dflash_use_draft_head, s, slots,
                                             ws.dflash_supp_ids, ws.dflash_supp_count);
                });
                us["07a_df_swa_attn_x5"] += timer.measure_us(s, [&] {
                    for (int l = 0; l < k::kDflashLayers; ++l) {
                        k::dflash_swa_attention_batched(
                            ws.dflash_q, ws.dflash_k, ws.dflash_v, st.dflash_k_ring_pool(l),
                            st.dflash_v_ring_pool(l), static_cast<const int32_t*>(d_slots.p),
                            ws.dflash_frontier, B, kBlk, df.config().sliding_window,
                            k::kDflashRingCapacity, df.config().is_causal, ws.dflash_attn_out,
                            ws.dflash_attn_ws, s);
                    }
                });
                const int32_t M_slots = B * slots;
                us["07b_df_draft_head"] += timer.measure_us(s, [&] {
                    fwd.draft_head(ws.dflash_n, M_slots, ws.logits, s);
                });
                us["07c_df_supp_512"] += timer.measure_us(s, [&] {
                    k::dflash_score_supplement_fp8(ws.dflash_n, M_slots, wts.full_lm_head().codes,
                                                   wts.full_lm_head().scales, ws.dflash_supp_ids,
                                                   ws.dflash_supp_count, ws.dflash_supp_logits, s);
                });
                us["07d_df_topk16"] += timer.measure_us(s, [&] {
                    k::dflash_topk16(ws.logits, M_slots, wts.draft_head().n, wts.draft_vocab(),
                                     ws.dflash_topk_ws, ws.dflash_topk_vals, ws.dflash_topk_ids, s,
                                     ws.dflash_supp_logits, ws.dflash_supp_ids,
                                     ws.dflash_supp_count);
                });
                us["07e_df_selector"] += timer.measure_us(s, [&] {
                    k::dflash_select_candidates_batched(
                        ws.dflash_topk_vals, ws.dflash_topk_ids, ws.dflash_g,
                        df.selector().predecessor_codebook, df.selector().successor_codebook,
                        static_cast<const int32_t*>(d_anc.p), ws.dflash_frontier,
                        static_cast<const uint32_t*>(d_seq.p),
                        static_cast<const k::SamplingConfig*>(d_cfg.p), B, slots,
                        static_cast<int32_t*>(d_drafts.p),
                        static_cast<k::DraftDistribution*>(d_dists.p), s, 0, true,
                        k::kDflashDraftSlots);
                });
            }
        }
        if (rt.tp_rank() == 0) {
            std::cout << "\n--- Stage Breakdown B=" << B << " T=" << T << " (M=" << M
                      << ", slots=" << slots << ", kBlk=" << kBlk << ") ---\n";
            for (const auto& [name, val] : us) {
                std::cout << "  " << std::left << std::setw(28) << name << std::right
                          << std::fixed << std::setprecision(1) << std::setw(8)
                          << (val / double(n_it)) << " us\n";
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("profile", std::move(sink)));

        RuntimeOptions opt;
        opt.model_dir = "/mnt/data/qwen4/nvfp4";
        opt.max_context = 16384;
        opt.prefill_chunk = 2048;
        int32_t ctx_pos   = 256;
        int32_t prefill_T = 0;
        int iters         = 10;
        bool batch_mode   = false;
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) opt.model_dir = argv[++i];
            else if (a == "--dflash-dir" && i + 1 < argc) opt.dflash_dir = argv[++i];
            else if (a == "--dflash-draft-head") opt.dflash_use_draft_head = true;
            else if (a == "--dflash-full-head") opt.dflash_use_draft_head = false;
            else if (a == "--batch") batch_mode = true;
            else if (a == "--max-running" && i + 1 < argc) opt.max_running = std::stoi(argv[++i]);
            else if ((a == "--loop" || a == "--loop-dir") && i + 1 < argc) opt.loop_dir = argv[++i];
            else if (a == "--loop-depth" && i + 1 < argc) opt.loop_depth = std::stoi(argv[++i]);
            else if ((a == "--loop-cd-omega" || a == "--loopcd-omega") && i + 1 < argc)
                opt.loop_cd_omega = std::stof(argv[++i]);
            else if (a == "--pos" && i + 1 < argc) ctx_pos = std::stoi(argv[++i]);
            else if (a == "--prefill-T" && i + 1 < argc) prefill_T = std::stoi(argv[++i]);
            else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
            else if (a == "--kv" && i + 1 < argc) {
                std::string_view kv = argv[++i];
                if (kv == "k8v8") opt.kv = k::QsaKvFormat::K8V8;
                else if (kv == "k8v4") opt.kv = k::QsaKvFormat::K8V4;
                else if (kv == "bf16") opt.kv = k::QsaKvFormat::BF16;
                else throw std::invalid_argument("unknown --kv: " + std::string(kv));
            }
            else if (a == "--no-mtp") opt.mtp = false;
            else if (a == "--tp-size" && i + 1 < argc) opt.tp_size = std::stoi(argv[++i]);
            else if (a == "--tp-rank" && i + 1 < argc) opt.tp_rank = std::stoi(argv[++i]);
            else if (a == "--tp-master" && i + 1 < argc) opt.tp_master_addr = argv[++i];
            else if (a == "--tp-port" && i + 1 < argc) opt.tp_master_port = std::stoi(argv[++i]);
            else if (a == "--tp-rail-a" && i + 1 < argc) opt.tp_rail_a = argv[++i];
            else if (a == "--tp-rail-b" && i + 1 < argc) opt.tp_rail_b = argv[++i];
            else if (a == "--tp-gid" && i + 1 < argc) opt.tp_gid_index = std::stoi(argv[++i]);
            else throw std::invalid_argument("unknown arg: " + std::string(a));
        }

        if (prefill_T > 0) {
            const int32_t aligned_chunk = ((prefill_T + dims::kMaxStepTokens - 1) /
                                           dims::kMaxStepTokens) *
                                          dims::kMaxStepTokens;
            opt.prefill_chunk = std::max(opt.prefill_chunk, aligned_chunk);
            opt.max_context   = std::max(opt.max_context, ctx_pos + prefill_T + 64);
        }

        if (batch_mode) {
            if (opt.max_running < 24) opt.max_running = 24;
            opt.kv_pages = std::max(opt.kv_pages, opt.max_running * ((ctx_pos + 1024 + 63) / 64));
        }

        ModelRuntime rt(opt);

        if (batch_mode) {
            profile_batch_matrix(rt, ctx_pos, iters);
            return 0;
        }

        if (prefill_T > 0) {
            rt.reset_sequence();
            if (ctx_pos > 0) {
                std::vector<int32_t> prefix(std::size_t(ctx_pos), 100);
                rt.prefill(prefix);
            }
            profile_step_breakdown(rt, prefill_T, iters, /*is_prefill=*/true);
            return 0;
        }

        StepRunner runner(rt, /*use_graphs=*/true, rt.options().mtp, false, rt.has_dflash());

        // Prefill `ctx_pos` tokens
        std::vector<int32_t> prompt(std::size_t(ctx_pos), 100);
        rt.reset_sequence();
        rt.prefill(prompt);

        // 1. Measure actual CUDA-graphed T=1 and T=4 wall-clock step time
        auto r0 = runner.first_token(ctx_pos);
        int32_t anchor = r0.licensed[0];
        // Warmup graphs so GPU settles at steady-state P0 clocks
        for (int i = 0; i < 30; ++i) {
            auto r = runner.step(anchor, {}, false);
            anchor = r.licensed[r.count - 1];
        }
        double sum_t1 = 0.0;
        for (int i = 0; i < 40; ++i) {
            auto r = runner.step(anchor, {}, false);
            sum_t1 += r.seconds;
            anchor = r.licensed[r.count - 1];
        }
        if (rt.tp_rank() == 0) {
            std::cout << std::fixed << std::setprecision(2)
                      << "CUDA-graph T=1 decode: " << (sum_t1 / 40.0 * 1e6) << " us/step ("
                      << (40.0 / sum_t1) << " tok/s)\n";
        }

        if (rt.options().mtp || rt.has_dflash()) {
            const char* tag = rt.has_dflash() ? "DFlash2" : "MTP";
            auto measure_width = [&](int drafts) {
                std::vector<int32_t> d(std::size_t(drafts), 100);
                for (int i = 0; i < 8; ++i) {
                    auto r = runner.step(anchor, d, false);
                    anchor = r.licensed[r.count - 1];
                }
                double sum = 0.0;
                for (int i = 0; i < 40; ++i) {
                    auto r = runner.step(anchor, d, false);
                    sum += r.seconds;
                    anchor = r.licensed[r.count - 1];
                }
                if (rt.tp_rank() == 0) {
                    std::cout << "CUDA-graph T=" << (drafts + 1) << " verify+" << tag << ": "
                              << (sum / 40.0 * 1e6) << " us/step (" << (40.0 / sum)
                              << " steps/s)\n";
                }
            };
            measure_width(1);
            measure_width(2);
            measure_width(3);
            measure_width(4);
            if (rt.has_dflash()) {
                measure_width(5);
                measure_width(6);
                measure_width(7);
            }
        }

        // 2. Stage-by-stage breakdown
        rt.reset_sequence();
        rt.prefill(prompt);
        profile_step_breakdown(rt, rt.has_dflash() ? 8 : 1, iters);
        if (!rt.has_dflash()) {
            rt.reset_sequence();
            rt.prefill(prompt);
            profile_step_breakdown(rt, 4, iters);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
