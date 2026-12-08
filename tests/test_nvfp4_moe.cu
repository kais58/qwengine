// GPU kernel tests for NVFP4 MoE (decode/verify + prefill + separate gate/up factors) and
// startup FP8-row / NVFP4 expert quantization against FP64 CPU reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kI    = dims::kExpertInter;  // 512
constexpr int kE    = dims::kExperts;      // 256
constexpr int kTopK = dims::kTopK;         // 8
constexpr int kRld  = dims::kRouterRows;   // 257

double e2m1_decode(uint8_t nibble) {
    static constexpr double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nibble & 0xF];
}

double e4m3_decode(uint8_t byte) {
    __nv_fp8_e4m3 v;
    v.__x = byte;
    return double(float(v));
}

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_nvfp4_moe_decode_and_prefill() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Keep E4M3 scales well-behaved positive finite values (exponent 4..9, mantissa 0..7).
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // Populate a subset of experts densely (all 256 allocated, router picks among 0..31 so CPU
    // oracle only needs to inspect active experts, keeping the test sub-second).
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kI / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0);
    std::vector<uint8_t> h_w13_s(w13_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    std::vector<uint8_t> h_w2(w2_bytes, 0);
    std::vector<uint8_t> h_w2_s(w2_scale_bytes, 0);

    constexpr int kActiveExperts = 24;
    for (int e = 0; e < kActiveExperts; ++e) {
        // Deliberately distinct gate vs up weight_scale_2 to verify row-parity factor selection!
        h_gfac[e] = 0.015f + 0.002f * float(e % 7);
        h_ufac[e] = 0.031f + 0.003f * float((e + 3) % 5);
        h_dfac[e] = 0.020f + 0.001f * float(e % 9);

        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 2); ++i) {
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 16); ++i) {
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 2); ++i) {
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 16); ++i) {
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);

    constexpr int kMaxT = 280;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_inj(kMaxT * 4 * sizeof(float));
    DeviceBuffer d_X_dec(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_X_pre(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    auto run_case = [&](int T, bool check_decode) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        std::vector<float> h_inj(std::size_t(T) * 4);
        std::vector<float> h_X0(std::size_t(T) * 4 * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e) {
                h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            }
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
        for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
        for (auto& v : h_X0) v = fdist(rng) * 0.2f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_pre.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, T, exp, static_cast<const float*>(d_yshared.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_pre.p), pre_ws, nullptr);

        std::vector<float> h_X_pre(h_X0.size());
        CUDA_CHECK(cudaMemcpy(h_X_pre.data(), d_X_pre.p, h_X_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> h_X_dec;
        if (check_decode) {
            CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, dec_ws.idx, dec_ws.wts, nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, dec_ws.idx, exp, dec_ws.act, false, nullptr);
            moe_down_combine_decode(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_dec.p),
                                    false, nullptr);
            h_X_dec.resize(h_X0.size());
            CUDA_CHECK(cudaMemcpy(h_X_dec.data(), d_X_dec.p, h_X_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU FP64 oracle for tokens spanning every 8-token group (verifying exact routing +
        // separate gate/up factors + SwiGLU + GR write).
        std::vector<int> check_tokens = {0};
        for (int cand : {7, 8, 15, 16, T - 1}) {
            if (cand > 0 && cand < T &&
                std::find(check_tokens.begin(), check_tokens.end(), cand) == check_tokens.end()) {
                check_tokens.push_back(cand);
            }
        }
        double max_rel_pre = 0.0, max_rel_dec = 0.0, max_rel_diff = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(), [&](int a, int b) {
                if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                return a < b;
            });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

            std::vector<double> y_acc(kH, 0.0);
            for (int h = 0; h < kH; ++h) y_acc[h] = double(h_yshared[std::size_t(t) * kH + h]);

            for (int k = 0; k < kTopK; ++k) {
                const int e = order[k];
                const double wk = probs[e] / wsum;
                const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
                const uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
                std::vector<double> act(kI);
                for (int i = 0; i < kI; ++i) {
                    double acc_g = 0.0, acc_u = 0.0;
                    const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                    const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                    const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                    const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                    for (int blk = 0; blk < kH / 16; ++blk) {
                        const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                        const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t bg = rg[blk * 8 + j];
                            const uint8_t bu = ru[blk * 8 + j];
                            const double x0 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                            const double x1 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                            acc_g += (e2m1_decode(bg & 0xF) * x0 + e2m1_decode(bg >> 4) * x1) * sc_g;
                            acc_u += (e2m1_decode(bu & 0xF) * x0 + e2m1_decode(bu >> 4) * x1) * sc_u;
                        }
                    }
                    // Act is rounded to BF16 between up and down projections.
                    act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                }
                const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
                const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
                for (int h = 0; h < kH; ++h) {
                    double acc = 0.0;
                    const uint8_t* r2 = w2_e + std::size_t(h) * (kI / 2);
                    const uint8_t* s2 = s2_e + std::size_t(h) * (kI / 16);
                    for (int blk = 0; blk < kI / 16; ++blk) {
                        const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t b = r2[blk * 8 + j];
                            acc += (e2m1_decode(b & 0xF) * act[blk * 16 + 2 * j] +
                                    e2m1_decode(b >> 4) * act[blk * 16 + 2 * j + 1]) * sc;
                        }
                    }
                    y_acc[h] += wk * acc;
                }
            }

            double err_pre_sq = 0.0, err_dec_sq = 0.0, diff_sq = 0.0, ref_sq = 0.0;
            for (int s = 0; s < 4; ++s) {
                const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                for (int h = 0; h < kH; ++h) {
                    const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                    const double ref = double(h_X0[idx]) + inj_s * y_acc[h];
                    const double vp  = double(h_X_pre[idx]);
                    err_pre_sq += (vp - ref) * (vp - ref);
                    ref_sq     += ref * ref;
                    if (check_decode) {
                        const double vd = double(h_X_dec[idx]);
                        err_dec_sq += (vd - ref) * (vd - ref);
                        diff_sq    += (vd - vp) * (vd - vp);
                    }
                }
            }
            max_rel_pre = std::max(max_rel_pre, std::sqrt(err_pre_sq / ref_sq));
            if (check_decode) {
                max_rel_dec  = std::max(max_rel_dec, std::sqrt(err_dec_sq / ref_sq));
                max_rel_diff = std::max(max_rel_diff, std::sqrt(diff_sq / ref_sq));
            }
        }
        std::cout << "  MoE T=" << T << " prefill_rel_rmse=" << max_rel_pre;
        if (check_decode) {
            std::cout << " decode_rel_rmse=" << max_rel_dec << " dec_vs_pre=" << max_rel_diff;
        }
        std::cout << "\n";
        // T <= 256 uses exact FP16/BF16 MMA (1.5e-2) unless fp4_tm16 is forced (2.5e-2);
        // T > 256 uses 2-term residual NVFP4 (~0.9% per GEMM, ~1.7% chained through SwiGLU).
        const char* bmode    = std::getenv("QWENGINE_MOE_BATCH_MODE");
        const bool is_fp4_16 = (bmode != nullptr && std::string_view(bmode) == "fp4_tm16");
        const double pre_tol = (T <= 256 && !is_fp4_16) ? 1.5e-2 : 2.5e-2;
        require(max_rel_pre < pre_tol, "NVFP4 MoE prefill relative RMSE too large");
        if (check_decode) {
            require(max_rel_dec < 5e-3, "NVFP4 MoE decode relative RMSE too large");
            require(max_rel_diff < pre_tol, "NVFP4 MoE decode vs prefill mismatch");
        }
    };

    run_case(1, true);
    run_case(4, true);
    run_case(8, true);
    run_case(16, true);
    run_case(24, true);
    run_case(35, false);
    run_case(64, false);
    run_case(96, false);
    run_case(128, false);
    run_case(280, false);
}

void test_nvfp4_moe_prefill_tp2_batched() {
    std::mt19937 rng(9001);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    constexpr int inter_dim           = 256;
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * inter_dim) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * inter_dim) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (inter_dim / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (inter_dim / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0), h_w13_s(w13_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    std::vector<uint8_t> h_w2(w2_bytes, 0), h_w2_s(w2_scale_bytes, 0);

    // Populate 16 experts so at M = 48..96 some experts exceed 8 tokens (exercising grp=1 AND
    // multi-tile TM=16 boundaries) while others have <= 8 tokens!
    constexpr int kActiveExperts = 16;
    for (int e = 0; e < kActiveExperts; ++e) {
        h_gfac[e] = 0.013f + 0.002f * float(e % 5);
        h_ufac[e] = 0.027f + 0.003f * float((e + 1) % 7);
        h_dfac[e] = 0.018f + 0.001f * float(e % 6);
        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * inter_dim) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * inter_dim) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * inter_dim) * (kH / 2); ++i)
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        for (std::size_t i = 0; i < std::size_t(2 * inter_dim) * (kH / 16); ++i)
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (inter_dim / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (inter_dim / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (inter_dim / 2); ++i)
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        for (std::size_t i = 0; i < std::size_t(kH) * (inter_dim / 16); ++i)
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);
    exp.inter_dim       = inter_dim;

    constexpr int kMaxT = 128;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_partial(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    const char* bmode    = std::getenv("QWENGINE_MOE_BATCH_MODE");
    const bool is_fp4_16 = (bmode != nullptr && std::string_view(bmode) == "fp4_tm16");
    const double tol     = is_fp4_16 ? 2.5e-2 : 1.5e-2;

    for (int T : {8, 16, 24, 32, 48, 64, 96, 128}) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e)
                h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill_routed(static_cast<const __nv_bfloat16*>(d_x.p),
                           static_cast<const float*>(d_router.p), kRld, T, exp, pre_ws, nullptr);
        moe_prefill_combine(T, static_cast<const float*>(d_yshared.p), nullptr, nullptr, pre_ws,
                            nullptr, nullptr, static_cast<__nv_bfloat16*>(d_partial.p));

        std::vector<__nv_bfloat16> h_partial(std::size_t(T) * kH);
        CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial.p, h_partial.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());

        double max_rel = 0.0;
        for (int t : {0, T / 2, T - 1}) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax        = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(), [&](int a, int b) {
                if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                return a < b;
            });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];
            std::vector<double> y_acc(kH);
            for (int h = 0; h < kH; ++h) y_acc[h] = double(h_yshared[std::size_t(t) * kH + h]);
            for (int k = 0; k < kTopK; ++k) {
                const int e          = order[k];
                const double wk      = probs[e] / wsum;
                const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * inter_dim) * (kH / 2);
                const uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * inter_dim) * (kH / 16);
                std::vector<double> act(inter_dim);
                for (int i = 0; i < inter_dim; ++i) {
                    double acc_g = 0.0, acc_u = 0.0;
                    const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                    const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                    const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                    const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                    for (int blk = 0; blk < kH / 16; ++blk) {
                        const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                        const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t bg = rg[blk * 8 + j];
                            const uint8_t bu = ru[blk * 8 + j];
                            const double x0  = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                            const double x1  = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                            acc_g += (e2m1_decode(bg & 0xF) * x0 + e2m1_decode(bg >> 4) * x1) * sc_g;
                            acc_u += (e2m1_decode(bu & 0xF) * x0 + e2m1_decode(bu >> 4) * x1) * sc_u;
                        }
                    }
                    act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                }
                const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (inter_dim / 2);
                const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (inter_dim / 16);
                for (int h = 0; h < kH; ++h) {
                    double acc       = 0.0;
                    const uint8_t* r2 = w2_e + std::size_t(h) * (inter_dim / 2);
                    const uint8_t* s2 = s2_e + std::size_t(h) * (inter_dim / 16);
                    for (int blk = 0; blk < inter_dim / 16; ++blk) {
                        const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t b = r2[blk * 8 + j];
                            acc += (e2m1_decode(b & 0xF) * act[blk * 16 + 2 * j] +
                                    e2m1_decode(b >> 4) * act[blk * 16 + 2 * j + 1]) *
                                   sc;
                        }
                    }
                    y_acc[h] += wk * acc;
                }
            }
            double err_sq = 0.0, ref_sq = 0.0;
            for (int h = 0; h < kH; ++h) {
                const double ref = y_acc[h];
                const double got = bf16_to_f64(h_partial[std::size_t(t) * kH + h]);
                err_sq += (got - ref) * (got - ref);
                ref_sq += ref * ref;
            }
            max_rel = std::max(max_rel, std::sqrt(err_sq / ref_sq));
        }
        std::cout << "  MoE prefill_tp2_partial I=256 T=" << T << " rel_rmse=" << max_rel << "\n";
        require(max_rel < tol, "NVFP4 MoE TP=2 partial prefill relative RMSE too large");
    }
}

void bench_nvfp4_moe_tp2() {
    constexpr int inter_dim           = 256;
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * inter_dim) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * inter_dim) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (inter_dim / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (inter_dim / 16);
    const double bytes_per_expert     = double(w13_bytes + w13_scale_bytes + w2_bytes + w2_scale_bytes) / double(kE);

    // Allocate 16 distinct layer weight banks (> 3.6 GiB) so benchmark cycles across layers and
    // defeats the 24 MiB L2 cache just like real 40-layer serving.
    constexpr int kBanks = 16;
    std::vector<DeviceBuffer> w13_b, w13s_b, w2_b, w2s_b;
    for (int b = 0; b < kBanks; ++b) {
        w13_b.emplace_back(w13_bytes);
        w13s_b.emplace_back(w13_scale_bytes);
        w2_b.emplace_back(w2_bytes);
        w2s_b.emplace_back(w2_scale_bytes);
        w13_b.back().fill(0x21 + b);
        w13s_b.back().fill(0x38);
        w2_b.back().fill(0x32 + b);
        w2s_b.back().fill(0x38);
    }
    DeviceBuffer d_fac(kE * sizeof(float));
    std::vector<float> h_fac(kE, 0.02f);
    CUDA_CHECK(cudaMemcpy(d_fac.p, h_fac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int kMaxT = 128;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_partial(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes(kMoeDecodeMaxTokens));
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p, kMoeDecodeMaxTokens);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);
    d_x.fill(0x3c);
    d_yshared.fill(0);

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    const char* bmode = std::getenv("QWENGINE_MOE_BATCH_MODE");
    const char* f16   = std::getenv("QWENGINE_MOE_FP16_MMA");
    std::cout << "[bench_nvfp4_moe_tp2] I=256 mode=" << (bmode ? bmode : "reg128")
              << " fp16_mma=" << (f16 ? f16 : "default") << "\n";
    std::cout << std::fixed << std::setprecision(1);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int M : {8, 12, 16, 24, 32, 48, 64, 96, 128}) {
        std::vector<float> h_router(std::size_t(M) * kRld, 0.0f);
        std::array<bool, kE> seen{};
        for (int t = 0; t < M; ++t) {
            for (int e = 0; e < kE; ++e) h_router[std::size_t(t) * kRld + e] = udist(rng);
            std::vector<int> ord(kE);
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + kTopK, ord.end(), [&](int a, int b) {
                return h_router[std::size_t(t) * kRld + a] > h_router[std::size_t(t) * kRld + b];
            });
            for (int k = 0; k < kTopK; ++k) seen[std::size_t(ord[k])] = true;
        }
        int uniq = 0;
        for (bool s : seen) uniq += s ? 1 : 0;
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float),
                              cudaMemcpyHostToDevice));

        auto make_exp = [&](int b) {
            Nvfp4Experts e{};
            e.w13             = static_cast<const uint8_t*>(w13_b[std::size_t(b)].p);
            e.w13_scale       = static_cast<const uint8_t*>(w13s_b[std::size_t(b)].p);
            e.w13_gate_factor = static_cast<const float*>(d_fac.p);
            e.w13_up_factor   = static_cast<const float*>(d_fac.p);
            e.w2              = static_cast<const uint8_t*>(w2_b[std::size_t(b)].p);
            e.w2_scale        = static_cast<const uint8_t*>(w2s_b[std::size_t(b)].p);
            e.w2_factor       = static_cast<const float*>(d_fac.p);
            e.inter_dim       = inter_dim;
            return e;
        };

        // Benchmark moe_prefill (batched path)
        for (int w = 0; w < 4; ++w) {
            moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_router.p), kRld, M, make_exp(w % kBanks),
                        static_cast<const float*>(d_yshared.p), nullptr, nullptr, pre_ws, nullptr,
                        nullptr, static_cast<__nv_bfloat16*>(d_partial.p));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        constexpr int kIters = 32;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < kIters; ++i) {
            moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_router.p), kRld, M, make_exp(i % kBanks),
                        static_cast<const float*>(d_yshared.p), nullptr, nullptr, pre_ws, nullptr,
                        nullptr, static_cast<__nv_bfloat16*>(d_partial.p));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float pre_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&pre_ms, ev0, ev1));
        const double pre_us  = double(pre_ms) * 1000.0 / double(kIters);
        const double pre_gbs = (double(uniq) * bytes_per_expert) / (pre_us * 1e3);

        std::cout << "  M=" << std::setw(3) << M << " uniq=" << std::setw(3) << uniq
                  << "  batched=" << std::setw(6) << pre_us << " us (" << std::setw(5) << pre_gbs
                  << " GB/s)";

        if (M <= kMoeDecodeMaxTokens) {
            for (int w = 0; w < 4; ++w) {
                auto ex = make_exp(w % kBanks);
                moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx,
                                 dec_ws.wts, nullptr);
                moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx, ex,
                              dec_ws.act, true, nullptr);
                moe_down_combine_decode_partial(dec_ws.act, M, dec_ws.idx, dec_ws.wts, ex,
                                                static_cast<const float*>(d_yshared.p),
                                                static_cast<__nv_bfloat16*>(d_partial.p), false,
                                                nullptr);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < kIters; ++i) {
                auto ex = make_exp(i % kBanks);
                moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, dec_ws.idx,
                                 dec_ws.wts, nullptr);
                moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), M, dec_ws.idx, ex,
                              dec_ws.act, true, nullptr);
                moe_down_combine_decode_partial(dec_ws.act, M, dec_ws.idx, dec_ws.wts, ex,
                                                static_cast<const float*>(d_yshared.p),
                                                static_cast<__nv_bfloat16*>(d_partial.p), false,
                                                nullptr);
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float dec_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&dec_ms, ev0, ev1));
            const double dec_us  = double(dec_ms) * 1000.0 / double(kIters);
            const double dec_gbs = (double(uniq) * bytes_per_expert) / (dec_us * 1e3);
            std::cout << "  decode=" << std::setw(6) << dec_us << " us (" << std::setw(5) << dec_gbs
                      << " GB/s)";
        }
        std::cout << "\n";
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

void test_nvfp4_moe_decode_wide_and_tp2() {
    auto run_for_inter = [](int inter_dim) {
        std::mt19937 rng(inter_dim == 256 ? 777 : 555);
        std::uniform_int_distribution<int> nib_dist(0, 15);
        std::uniform_int_distribution<int> exp_dist(4, 9);
        std::uniform_int_distribution<int> man_dist(0, 7);
        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

        const std::size_t w13_bytes       = std::size_t(kE) * (2 * inter_dim) * (kH / 2);
        const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * inter_dim) * (kH / 16);
        const std::size_t w2_bytes        = std::size_t(kE) * kH * (inter_dim / 2);
        const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (inter_dim / 16);

        std::vector<uint8_t> h_w13(w13_bytes, 0);
        std::vector<uint8_t> h_w13_s(w13_scale_bytes, 0);
        std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
        std::vector<uint8_t> h_w2(w2_bytes, 0);
        std::vector<uint8_t> h_w2_s(w2_scale_bytes, 0);

        constexpr int kActiveExperts = 32;
        for (int e = 0; e < kActiveExperts; ++e) {
            h_gfac[e] = 0.014f + 0.002f * float(e % 7);
            h_ufac[e] = 0.029f + 0.003f * float((e + 2) % 5);
            h_dfac[e] = 0.019f + 0.001f * float(e % 9);

            uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * inter_dim) * (kH / 2);
            uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * inter_dim) * (kH / 16);
            for (std::size_t i = 0; i < std::size_t(2 * inter_dim) * (kH / 2); ++i) {
                w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
            }
            for (std::size_t i = 0; i < std::size_t(2 * inter_dim) * (kH / 16); ++i) {
                s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
            }
            uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (inter_dim / 2);
            uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (inter_dim / 16);
            for (std::size_t i = 0; i < std::size_t(kH) * (inter_dim / 2); ++i) {
                w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
            }
            for (std::size_t i = 0; i < std::size_t(kH) * (inter_dim / 16); ++i) {
                s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
            }
        }

        DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
        DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)),
            d_dfac(kE * sizeof(float));
        DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
        CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

        Nvfp4Experts exp{};
        exp.w13             = static_cast<const uint8_t*>(d_w13.p);
        exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
        exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
        exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
        exp.w2              = static_cast<const uint8_t*>(d_w2.p);
        exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
        exp.w2_factor       = static_cast<const float*>(d_dfac.p);
        exp.inter_dim       = inter_dim;

        constexpr int kMaxM = kMoeDecodeMaxTokens;
        DeviceBuffer d_x(kMaxM * kH * sizeof(__nv_bfloat16));
        DeviceBuffer d_router(kMaxM * kRld * sizeof(float));
        DeviceBuffer d_yshared(kMaxM * kH * sizeof(float));
        DeviceBuffer d_inj(kMaxM * 4 * sizeof(float));
        DeviceBuffer d_X(kMaxM * 4 * kH * sizeof(float));
        DeviceBuffer d_partial(kMaxM * kH * sizeof(__nv_bfloat16));
        DeviceBuffer d_ws(moe_decode_workspace_bytes(kMaxM));
        MoeDecodeWorkspace ws = make_moe_decode_workspace(d_ws.p, kMaxM);

        for (int M : {12, 16, 17, 24}) {
            std::vector<__nv_bfloat16> h_x(std::size_t(M) * kH);
            std::vector<float> h_router(std::size_t(M) * kRld, -50.0f);
            std::vector<float> h_yshared(std::size_t(M) * kH);
            std::vector<float> h_inj(std::size_t(M) * 4);
            std::vector<float> h_X0(std::size_t(M) * 4 * kH);

            for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
            for (int t = 0; t < M; ++t) {
                for (int e = 0; e < kActiveExperts; ++e) {
                    h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
                }
                h_router[std::size_t(t) * kRld + kE] = 0.25f;
            }
            for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
            for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
            for (auto& v : h_X0) v = fdist(rng) * 0.2f;

            CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_X.p, h_X0.data(), h_X0.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));

            moe_route_decode(static_cast<const float*>(d_router.p), kRld, M, ws.idx, ws.wts,
                             nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), M, ws.idx, exp, ws.act, false,
                          nullptr);
            moe_down_combine_decode(ws.act, M, ws.idx, ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X.p),
                                    false, nullptr);
            moe_down_combine_decode_partial(ws.act, M, ws.idx, ws.wts, exp,
                                            static_cast<const float*>(d_yshared.p),
                                            static_cast<__nv_bfloat16*>(d_partial.p), false,
                                            nullptr);

            std::vector<float> h_X(h_X0.size());
            std::vector<__nv_bfloat16> h_partial(std::size_t(M) * kH);
            CUDA_CHECK(
                cudaMemcpy(h_X.data(), d_X.p, h_X.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial.p,
                                  h_partial.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());

            // Check boundary tokens across all 8-token groups (0, 7, 8, 15, 16, M-1).
            std::vector<int> check_tokens;
            for (int cand : {0, 1, 7, 8, 9, 15, 16, 17, M - 1}) {
                if (cand >= 0 && cand < M &&
                    std::find(check_tokens.begin(), check_tokens.end(), cand) ==
                        check_tokens.end()) {
                    check_tokens.push_back(cand);
                }
            }

            double max_rel_gr = 0.0, max_rel_partial = 0.0;
            for (int t : check_tokens) {
                const float* rrow = h_router.data() + std::size_t(t) * kRld;
                float rmax        = rrow[0];
                for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
                std::vector<double> probs(kE);
                double sum_exp = 0.0;
                for (int e = 0; e < kE; ++e) {
                    probs[e] = std::exp(double(rrow[e] - rmax));
                    sum_exp += probs[e];
                }
                for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
                std::vector<int> order(kE);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                                  [&](int a, int b) {
                                      if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                                      return a < b;
                                  });
                double wsum = 0.0;
                for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

                std::vector<double> y_acc(kH, 0.0);
                for (int h = 0; h < kH; ++h) y_acc[h] = double(h_yshared[std::size_t(t) * kH + h]);

                for (int k = 0; k < kTopK; ++k) {
                    const int e          = order[k];
                    const double wk      = probs[e] / wsum;
                    const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * inter_dim) * (kH / 2);
                    const uint8_t* s13_e =
                        h_w13_s.data() + std::size_t(e) * (2 * inter_dim) * (kH / 16);
                    std::vector<double> act(inter_dim);
                    for (int i = 0; i < inter_dim; ++i) {
                        double acc_g     = 0.0, acc_u = 0.0;
                        const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                        const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                        const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                        const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                        for (int blk = 0; blk < kH / 16; ++blk) {
                            const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                            const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                            for (int j = 0; j < 8; ++j) {
                                const uint8_t bg = rg[blk * 8 + j];
                                const uint8_t bu = ru[blk * 8 + j];
                                const double x0 =
                                    bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                                const double x1 =
                                    bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                                acc_g += (e2m1_decode(bg & 0xF) * x0 + e2m1_decode(bg >> 4) * x1) *
                                         sc_g;
                                acc_u += (e2m1_decode(bu & 0xF) * x0 + e2m1_decode(bu >> 4) * x1) *
                                         sc_u;
                            }
                        }
                        act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                    }
                    const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (inter_dim / 2);
                    const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (inter_dim / 16);
                    for (int h = 0; h < kH; ++h) {
                        double acc       = 0.0;
                        const uint8_t* r2 = w2_e + std::size_t(h) * (inter_dim / 2);
                        const uint8_t* s2 = s2_e + std::size_t(h) * (inter_dim / 16);
                        for (int blk = 0; blk < inter_dim / 16; ++blk) {
                            const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                            for (int j = 0; j < 8; ++j) {
                                const uint8_t b = r2[blk * 8 + j];
                                acc += (e2m1_decode(b & 0xF) * act[blk * 16 + 2 * j] +
                                        e2m1_decode(b >> 4) * act[blk * 16 + 2 * j + 1]) *
                                       sc;
                            }
                        }
                        y_acc[h] += wk * acc;
                    }
                }

                double err_gr_sq = 0.0, ref_gr_sq = 0.0;
                for (int s = 0; s < 4; ++s) {
                    const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                    for (int h = 0; h < kH; ++h) {
                        const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                        const double ref      = double(h_X0[idx]) + inj_s * y_acc[h];
                        const double got      = double(h_X[idx]);
                        err_gr_sq += (got - ref) * (got - ref);
                        ref_gr_sq += ref * ref;
                    }
                }
                max_rel_gr = std::max(max_rel_gr, std::sqrt(err_gr_sq / ref_gr_sq));

                double err_p_sq = 0.0, ref_p_sq = 0.0;
                for (int h = 0; h < kH; ++h) {
                    const double ref = y_acc[h];
                    const double got = bf16_to_f64(h_partial[std::size_t(t) * kH + h]);
                    err_p_sq += (got - ref) * (got - ref);
                    ref_p_sq += ref * ref;
                }
                max_rel_partial = std::max(max_rel_partial, std::sqrt(err_p_sq / ref_p_sq));
            }

            std::cout << "  MoE decode I=" << inter_dim << " M=" << M
                      << " gr_rel_rmse=" << max_rel_gr << " partial_rel_rmse=" << max_rel_partial
                      << "\n";
            require(max_rel_gr < 5e-3, "NVFP4 MoE wide decode GrWrite relative RMSE too large");
            require(max_rel_partial < 8e-3,
                    "NVFP4 MoE wide decode PartialBf16 relative RMSE too large");
        }
    };

    run_for_inter(512);
    run_for_inter(256);
}

void test_nvfp4_moe_prefill_tp2_partial() {
    constexpr int kInter         = 256;
    constexpr int kActiveExperts = 32;
    constexpr int kMaxT          = 280;

    std::mt19937 rng(909);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kInter) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kInter) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kInter / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kInter / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0);
    std::vector<uint8_t> h_w13_s(w13_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    std::vector<uint8_t> h_w2(w2_bytes, 0);
    std::vector<uint8_t> h_w2_s(w2_scale_bytes, 0);

    for (int e = 0; e < kActiveExperts; ++e) {
        h_gfac[e] = 0.015f + 0.002f * float(e % 7);
        h_ufac[e] = 0.030f + 0.003f * float((e + 1) % 5);
        h_dfac[e] = 0.021f + 0.001f * float(e % 9);

        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kInter) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kInter) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * kInter) * (kH / 2); ++i) {
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(2 * kInter) * (kH / 16); ++i) {
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kInter / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kInter / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (kInter / 2); ++i) {
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(kH) * (kInter / 16); ++i) {
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)),
        d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);
    exp.inter_dim       = kInter;

    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_partial_shared(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_partial_noshared(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    cudaStream_t main_stream = nullptr, bg_stream = nullptr;
    cudaEvent_t prep_ev = nullptr, y_shared_ready = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&bg_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&prep_ev, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&y_shared_ready, cudaEventDisableTiming));

    auto run_partial_case = [&](int T) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e) {
                h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            }
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.25f;

        CUDA_CHECK(cudaMemcpyAsync(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, main_stream));
        CUDA_CHECK(cudaMemcpyAsync(d_router.p, h_router.data(), h_router.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, main_stream));

        auto launch_with_async_yshared = [&](void* dst_partial) {
            CUDA_CHECK(cudaMemsetAsync(d_yshared.p, 0, h_yshared.size() * sizeof(float),
                                       main_stream));
            CUDA_CHECK(cudaMemsetAsync(dst_partial, 0x5a,
                                       std::size_t(T) * kH * sizeof(__nv_bfloat16), main_stream));
            CUDA_CHECK(cudaEventRecord(prep_ev, main_stream));
            CUDA_CHECK(cudaStreamWaitEvent(bg_stream, prep_ev, 0));
            CUDA_CHECK(cudaMemcpyAsync(d_yshared.p, h_yshared.data(),
                                       h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice,
                                       bg_stream));
            CUDA_CHECK(cudaEventRecord(y_shared_ready, bg_stream));
            moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const float*>(d_router.p), kRld, T, exp,
                        static_cast<const float*>(d_yshared.p), /*inj=*/nullptr, /*X=*/nullptr,
                        pre_ws, main_stream, /*next_gr=*/nullptr,
                        static_cast<__nv_bfloat16*>(dst_partial), y_shared_ready);
        };

        // 1. With async y_shared produced on bg_stream synchronized via y_shared_ready event.
        launch_with_async_yshared(d_partial_shared.p);

        // 2. With y_shared == nullptr.
        CUDA_CHECK(cudaMemsetAsync(d_partial_noshared.p, 0x5a,
                                   std::size_t(T) * kH * sizeof(__nv_bfloat16), main_stream));
        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p),
                    static_cast<const float*>(d_router.p), kRld, T, exp, /*y_shared=*/nullptr,
                    /*inj=*/nullptr, /*X=*/nullptr, pre_ws, main_stream, /*next_gr=*/nullptr,
                    static_cast<__nv_bfloat16*>(d_partial_noshared.p), /*y_shared_ready=*/nullptr);

        std::vector<__nv_bfloat16> h_shared(std::size_t(T) * kH);
        std::vector<__nv_bfloat16> h_noshared(std::size_t(T) * kH);
        CUDA_CHECK(cudaMemcpyAsync(h_shared.data(), d_partial_shared.p,
                                   h_shared.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                                   main_stream));
        CUDA_CHECK(cudaMemcpyAsync(h_noshared.data(), d_partial_noshared.p,
                                   h_noshared.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, main_stream));
        CUDA_CHECK(cudaStreamSynchronize(main_stream));
        CUDA_CHECK(cudaStreamSynchronize(bg_stream));

        // Verify boundary tokens against the FP64 CPU oracle.
        std::vector<int> check_tokens;
        for (int cand : {0, 1, 7, 63, 64, 127, 128, 255, 256, T - 1}) {
            if (cand >= 0 && cand < T &&
                std::find(check_tokens.begin(), check_tokens.end(), cand) == check_tokens.end()) {
                check_tokens.push_back(cand);
            }
        }
        double max_rel_shared = 0.0, max_rel_noshared = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax        = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                              [&](int a, int b) {
                                  if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                                  return a < b;
                              });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

            std::vector<double> y_routed(kH, 0.0);
            for (int k = 0; k < kTopK; ++k) {
                const int e          = order[k];
                const double wk      = probs[e] / wsum;
                const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kInter) * (kH / 2);
                const uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kInter) * (kH / 16);
                std::vector<double> act(kInter);
                for (int i = 0; i < kInter; ++i) {
                    double acc_g      = 0.0, acc_u = 0.0;
                    const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                    const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                    const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                    const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                    for (int blk = 0; blk < kH / 16; ++blk) {
                        const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                        const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t bg = rg[blk * 8 + j];
                            const uint8_t bu = ru[blk * 8 + j];
                            const double x0 =
                                bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                            const double x1 =
                                bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                            acc_g += (e2m1_decode(bg & 0xF) * x0 + e2m1_decode(bg >> 4) * x1) * sc_g;
                            acc_u += (e2m1_decode(bu & 0xF) * x0 + e2m1_decode(bu >> 4) * x1) * sc_u;
                        }
                    }
                    act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                }
                const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kInter / 2);
                const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kInter / 16);
                for (int h = 0; h < kH; ++h) {
                    double acc        = 0.0;
                    const uint8_t* r2 = w2_e + std::size_t(h) * (kInter / 2);
                    const uint8_t* s2 = s2_e + std::size_t(h) * (kInter / 16);
                    for (int blk = 0; blk < kInter / 16; ++blk) {
                        const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t b = r2[blk * 8 + j];
                            acc += (e2m1_decode(b & 0xF) * act[blk * 16 + 2 * j] +
                                    e2m1_decode(b >> 4) * act[blk * 16 + 2 * j + 1]) *
                                   sc;
                        }
                    }
                    y_routed[h] += wk * acc;
                }
            }

            double err_s_sq = 0.0, ref_s_sq = 0.0;
            double err_ns_sq = 0.0, ref_ns_sq = 0.0;
            for (int h = 0; h < kH; ++h) {
                const double ref_ns = y_routed[h];
                const double ref_s  = ref_ns + double(h_yshared[std::size_t(t) * kH + h]);
                const double vs     = bf16_to_f64(h_shared[std::size_t(t) * kH + h]);
                const double vns    = bf16_to_f64(h_noshared[std::size_t(t) * kH + h]);
                err_s_sq += (vs - ref_s) * (vs - ref_s);
                ref_s_sq += ref_s * ref_s;
                err_ns_sq += (vns - ref_ns) * (vns - ref_ns);
                ref_ns_sq += ref_ns * ref_ns;
            }
            max_rel_shared   = std::max(max_rel_shared, std::sqrt(err_s_sq / ref_s_sq));
            max_rel_noshared = std::max(max_rel_noshared, std::sqrt(err_ns_sq / ref_ns_sq));
        }

        std::cout << "  MoE prefill TP=2 I=" << kInter << " T=" << T
                  << " shared_rel_rmse=" << max_rel_shared
                  << " noshared_rel_rmse=" << max_rel_noshared << "\n";
        const char* bmode    = std::getenv("QWENGINE_MOE_BATCH_MODE");
        const bool is_fp4_16 = (bmode != nullptr && std::string_view(bmode) == "fp4_tm16");
        const double tol     = (T <= 256 && !is_fp4_16) ? 1.5e-2 : 3.0e-2;
        require(max_rel_shared < tol, "TP=2 prefill partial relative RMSE too large");
        require(max_rel_noshared < tol, "TP=2 prefill partial (no y_shared) relative RMSE too large");
    };

    run_partial_case(35);
    run_partial_case(280);

    CUDA_CHECK(cudaEventDestroy(y_shared_ready));
    CUDA_CHECK(cudaEventDestroy(prep_ev));
    CUDA_CHECK(cudaStreamDestroy(bg_stream));
    CUDA_CHECK(cudaStreamDestroy(main_stream));
}

void test_quantizers() {
    std::mt19937 rng(123);
    std::normal_distribution<float> ndist(0.0f, 0.03f);

    // 1. FP8 row quantizer round-trip.
    constexpr int N = 256, K = 2048;
    std::vector<__nv_bfloat16> h_src(N * K);
    for (auto& v : h_src) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_src(h_src.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_codes(N * K);
    DeviceBuffer d_scales(N * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_src.p, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_src.p), N, K,
                             static_cast<uint8_t*>(d_codes.p),
                             static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
    std::vector<uint8_t> h_codes(N * K);
    std::vector<__nv_bfloat16> h_scales(N);
    CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.p, h_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales.p, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double err_sq = 0.0, ref_sq = 0.0;
    for (int n = 0; n < N; ++n) {
        const double sc = bf16_to_f64(h_scales[n]);
        for (int k = 0; k < K; ++k) {
            const double ref = bf16_to_f64(h_src[n * K + k]);
            const double got = e4m3_decode(h_codes[n * K + k]) * sc;
            err_sq += (got - ref) * (got - ref);
            ref_sq += ref * ref;
        }
    }
    const double fp8_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_fp8_row rel_rmse=" << fp8_rel << "\n";
    require(fp8_rel < 0.04, "FP8 row quantization error too large");

    // 2. NVFP4 expert quantizer (interleaved gate_up) round-trip.
    constexpr int E = 4, EN = 2 * kI, EK = kH;
    std::vector<__nv_bfloat16> h_esrc(std::size_t(E) * EN * EK);
    for (auto& v : h_esrc) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_esrc(h_esrc.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ecodes(std::size_t(E) * EN * (EK / 2));
    DeviceBuffer d_escales(std::size_t(E) * EN * (EK / 16));
    DeviceBuffer d_efac(std::size_t(E) * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_esrc.p, h_esrc.data(), d_esrc.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_nvfp4_experts(static_cast<const __nv_bfloat16*>(d_esrc.p), E, EN, EK, true,
                                   static_cast<uint8_t*>(d_ecodes.p),
                                   static_cast<uint8_t*>(d_escales.p),
                                   static_cast<float*>(d_efac.p), nullptr);
    std::vector<uint8_t> h_ecodes(d_ecodes.bytes);
    std::vector<uint8_t> h_escales(d_escales.bytes);
    std::vector<float> h_efac(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_efac.data(), d_efac.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        const double fac = double(h_efac[e]);
        for (int row = 0; row < EN; ++row) {
            const int src_row = (row & 1) ? (kI + (row >> 1)) : (row >> 1);
            for (int blk = 0; blk < EK / 16; ++blk) {
                const double sc = e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (EK / 16) + blk]) * fac;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = h_ecodes[(std::size_t(e) * EN + row) * (EK / 2) + blk * 8 + j];
                    const double r0 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j]);
                    const double r1 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j + 1]);
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_nvfp4_experts rel_rmse=" << fp4_rel << "\n";
    require(fp4_rel < 0.16, "NVFP4 expert quantization error too large");

    // 3. FP8 block-128 expert quantizer (separate gate + up interleaved into w13) round-trip.
    constexpr int GN = kI, GK = kH;
    const int sr = GN / 128, sc_cols = GK / 128;
    std::vector<uint8_t> h_g8(std::size_t(E) * GN * GK), h_u8(std::size_t(E) * GN * GK);
    std::vector<float> h_gs(std::size_t(E) * sr * sc_cols), h_us(std::size_t(E) * sr * sc_cols);
    std::uniform_real_distribution<float> scdist(0.002f, 0.02f);
    for (auto& s : h_gs) s = scdist(rng);
    for (auto& s : h_us) s = scdist(rng);
    for (std::size_t i = 0; i < h_g8.size(); ++i) {
        h_g8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
        h_u8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
    }
    DeviceBuffer d_g8(h_g8.size()), d_u8(h_u8.size());
    DeviceBuffer d_gs(h_gs.size() * sizeof(float)), d_us(h_us.size() * sizeof(float));
    DeviceBuffer d_gfac2(E * sizeof(float)), d_ufac2(E * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_g8.p, h_g8.data(), h_g8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u8.p, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_us.p, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice));
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_g8.p),
                                           static_cast<const float*>(d_gs.p), E, GN, GK, 2, 0,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_gfac2.p), nullptr);
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_u8.p),
                                           static_cast<const float*>(d_us.p), E, GN, GK, 2, 1,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_ufac2.p), nullptr);
    std::vector<float> h_gf2(E), h_uf2(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gf2.data(), d_gfac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uf2.data(), d_ufac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        for (int row = 0; row < EN; ++row) {
            const bool is_up  = (row & 1) != 0;
            const int src_row = row >> 1;
            const double fac  = double(is_up ? h_uf2[e] : h_gf2[e]);
            const auto& src8  = is_up ? h_u8 : h_g8;
            const auto& srcs  = is_up ? h_us : h_gs;
            for (int blk = 0; blk < GK / 16; ++blk) {
                const double sc =
                    e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (GK / 16) + blk]) * fac;
                const double bs =
                    double(srcs[(std::size_t(e) * sr + (src_row >> 7)) * sc_cols + (blk >> 3)]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b =
                        h_ecodes[(std::size_t(e) * EN + row) * (GK / 2) + blk * 8 + j];
                    const std::size_t off =
                        (std::size_t(e) * GN + src_row) * GK + blk * 16 + 2 * j;
                    const double r0 = e4m3_decode(src8[off]) * bs;
                    const double r1 = e4m3_decode(src8[off + 1]) * bs;
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp8_fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_fp8_block128_to_nvfp4_experts rel_rmse=" << fp8_fp4_rel << "\n";
    require(fp8_fp4_rel < 0.16, "FP8->NVFP4 expert quantization error too large");
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") bench = true;
    }
    if (bench) {
        bench_nvfp4_moe_tp2();
        return 0;
    }
    std::cout << "[test_nvfp4_moe]\n";
    test_nvfp4_moe_decode_and_prefill();
    test_nvfp4_moe_prefill_tp2_batched();
    test_nvfp4_moe_decode_wide_and_tp2();
    test_nvfp4_moe_prefill_tp2_partial();
    test_quantizers();
    std::cout << "PASS\n";
    return 0;
}
